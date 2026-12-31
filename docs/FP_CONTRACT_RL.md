# Floating-Point Contract for cDPO, VfDPO and GS-CISPO

The offline objectives, the VfDPO learner, and the GS-CISPO learner use Tier T2
arithmetic. Exact CPU
and GPU results agree at 0 ULP. Operations use RNE, signed DAZ/FTZ and canonical
NaN, with FMA contraction and reassociation disabled. See
[preference optimization](FP_CONTRACT_DPO.md),
[target-row chunking](FP_CONTRACT_CHUNKED_LOSS.md), and
[LoRA resume](FP_CONTRACT_LORA_RESUME.md).

## Offline preference loss

Both objectives use the DPO pair log-ratio and its smoothed binary cross-entropy.
cDPO defaults to beta 0.1 and label smoothing 0.1. It supports a live detached
base, a cached detached base, or a cached attached-init reference. VfDPO defaults
to beta 0.02 and smoothing +0.0, and requires the v1 detached-base reference cache
for offline scoring. The online reference uses the same frozen base. Offline
smoothing applies only to the pair loss. Offline replay preserves rejected-then-
chosen accumulation and its existing dropout slots, and divides by pair count.

## Rollout rows and sampling

Each update selects encoded shared prefixes in pair order, cycling within the
update if it requests two slots and has one pair. Each slot starts with an
unpadded batch of one and dropout disabled. The stop IDs are sorted, unique
in-vocabulary tokenizer EOS IDs and, in chat format, the single-token turn close
when present. The emission that hits a stop ID belongs to the trajectory. The
horizon also terminates a trajectory. Each slot must finish with at least one
finite emission. A cancelled or invalid slot aborts the entire proposed update.

The final hidden row of the prefix predicts the next token. Apply final norm and
HeadPost, convert to F32, and compute the [shifted partition](FP_CONTRACT_DPO.md)
with the P2 maximum rule:

```text
y = sub(z, max(z))
l = log(tree_sum(exp(y)))
logp = gather(sub(y, l), a)
lse = add(max(z), l)
z_a = gather(z, a)
```

Gather the selected post-HeadPost F32 logit directly. Only per-token scalars
survive each head chunk. The online path holds at most one vocabulary row per
prefix, and prompt, pad and ignored labels do not enter the target reductions.

`exact-cacheless-prefix-v1` uses fixed RoPE and an identical unpadded, cacheless
prefix schedule and Exact non-split matmul for emission, the independent first
learner forward, and one-prefix-at-a-time replay. `fast-native-kv-v1` uses Fast
Flash attention, Fast matmul and a fresh native KV cache per slot. It suspends
activation checkpointing and releases each slot's cache before restoring the
model's original mode and checkpoint settings. This restoration precedes any
learner or reference evaluation.

Both schedules sample a categorical from the shifted partition of `div(z, T)`
using Philox with the stateless key below. The reported sample log probability
comes from this same pre-truncation row. The Exact learner independently scores
the same history and temperature in the same head chunk as its unit-temperature
score. At T=1 the partition is shared. The Bellman value always uses the
unit-temperature absolute LSE.

```text
Key::new(seed).fold_in(0x56464450).fold_in(completed_steps).fold_in(slot).fold_in(h)
```

The update, slot and emission indices are zero-based checked u32 values. The
rollout seed is independent of adapter initialization and dropout. Retrying the
same proposed update uses the same keys.

## Bellman residual and VJP

The online reference evaluates the emitted IDs at unit temperature on the
Exact cacheless prefix schedule. It clears adapter overrides, enters the
detached reference guard with tracing disabled, and bypasses the offline cache.

For each token, use the next row's unit-temperature absolute LSE inside the same
rollout. The last row of either terminal kind uses literal +0.0 for `v`.

```text
q = mul(beta, z_a)
r = mul(beta, ref_logp)
v = stopgrad(mul(beta, lse_next))       # nonterminal
e = sub(sub(q, r), v)
p = mul(e, e)
inv_N = div(1.0, N_valid)
L_on = mul(tree_sum(p), inv_N)
L = add(L_off, mul(alpha, L_on))

g = mul(alpha, inv_N)
seed_z_a = mul(add(mul(g, e), mul(g, e)), beta)
```

Check operands and results for finiteness. The fixed reduction traverses slots
then emissions. Backpropagate only through the current selected logit, seed each
prefix with its scalar `seed_z_a`, and fold its evaluated leaf VJP in emission
order beginning with the first emission. The reference and successor have zero
VJP. Compute offline and online branches separately, add leaves in
`offline + online` order, and commit once.

## Drift and persistence

For each emission, compute `d = sub(logp_q, logp_t2_init)`. The committed
`opt_step` carries `kl_t1_t2_est = mul(tree_sum(d), inv_N)` and
`p99_abs_logp_drift = sorted(abs(d))[N - floor(N / 100) - 1]` along with
`N`, `T` and `schedule`. Exact requires identical bits for each independently
computed log probability and literal +0.0 bits for both metrics, even without
telemetry. Empty or non-finite trajectories and Exact parity failures abort
before adapter, optimizer, dropout or step-counter commits. Aborts emit no
optimizer-step record.

The optional v1 `preference_objective` binds the loss, canonical F32 parameter
bits, and reference provenance. VfDPO also binds alpha, slot count, horizon,
temperature, schedule, stop IDs, RNG version 1, rollout seed and the Fast
backend/kernel schedule identity when applicable. Checkpoint identity binds
these fields in typed order after Tail-EMA. Resume restores omitted settings
and checks explicit parameters and effective anchor and schedule before mapping
weights and again before install. Exact can resume across devices. Fast checks
the live GPU, build and T1 threshold tuple against the saved identity before
adapter install and at rollout entry. All slots use the verified threshold
tuple with M5 tensor ops disabled, as recorded by the
`Fast/Flash/Fast/native-default/no-m5-tensor-v1` policy suffix. Fast emission
suspends the training checkpoint schedule, including SAC, and restores it
before Exact replay. Periodic, yield and final checkpoints retain this binding.

The Exact test compares token IDs, row scalars, residuals, gradients and
split-resume results bitwise. The T3 central finite-difference check freezes
the bootstrap and uses h = 2^-10 and tolerance 2^-10 * max(1, |slope|).

## CLI scope

`--loss cdpo` accepts the DPO reference options, including attached-init with
its bound cache. `--loss vfdpo` supports resident plain LoRA on fixed-RoPE
Llama, Qwen2 and Qwen3 HF and GGUF models with a frozen head. Warm-start
requires `--allow-base-ref`. `--vfdpo-alpha` defaults to 0.04,
`--rollouts-per-step` to 1 (allowed 1–2), `--rollout-max-tokens` to 32
(positive u32 and within model context with each prompt), `--rollout-temp` to
1.0 (positive normal F32), and `--rollout-seed` to 0. `--exact-rollouts`
selects Exact on GPU. CPU uses Exact. See the
[CLI reference](CLI_REFERENCE.md) for training and checkpoint options.

## GS-CISPO rollout cohorts

An accepted group owns all `U` learner updates in a cohort. Keep sampled IDs,
behavior log probabilities, rewards and detached reference log probabilities
fixed across those updates. Fresh CPU and `--exact-rollouts` use `exact-cacheless-prefix-v1`. Fresh
GPU uses the qualified VfDPO Fast policy when available (`FastRolloutGuard` with
`T1ThresholdsGuard` and `M5TensorOverrideGuard::disable()`, restoring Exact
before learner scoring, reference scoring, and replay). Exact behavior,
learner and reference use the same unpadded, cacheless batch-of-one prefixes.
Divide post-HeadPost F32 logits by the same positive normal F32 temperature
before forming the shifted partition for sampling and scoring. Sample from the entire distribution.
Disable dropout for rollout and learner. Derive each emission key as follows.

```text
Key::new(rollout_seed).fold_in(0x47534349).fold_in(cohort_start_step)
    .fold_in(attempt).fold_in(slot).fold_in(position)
```

Indices are checked zero-based u32 values. A transport retry reuses the sampled
group. Retain emitted EOS and any sampled pad-valued IDs. A thought-cycle halt (`ThoughtCycleObserver` over XML `<think>` tokens, disabled
when `rollout_max_tokens < 32`) retains the triggering action and reports
`loop_guard` without injecting tokens or changing sampling, taking precedence
over `stop_ids` when both trigger on the same emission. Pack score rows in group, slot and position order, dropping
masked and structural rows before gather while keeping causal input. Each
sequence must have at least one packed action, and total `N` must be below
`16_777_216`.

## DAPO admission, GDPO and GSSPO

Round reward literals directly to F32 with RNE, canonicalize zero (including
DAZ) and reject non-finite values. In rollout order, return literal +0 for all
entries when the inputs are equal. Otherwise use population variance.

```text
mu = div(tree_sum(x), G)
c = sub(x, mu)
v = div(tree_sum(mul(c, c)), G)
sigma = sqrt(v)
normalized = div(c, sigma)             # +0 when sigma == 0
```

Reject non-finite intermediates. DAPO discards scalar groups with zero variance
or component groups without a positive-weight varying component before length
or span shaping, reference scoring, or backward. Advance the dataset cursor for
each attempted group. Exhausting the attempt limit aborts the cohort before any
update. In GDPO component mode, normalize columns in slot order, fold weighted
contributions from +0 by ascending UTF-8 key, then standardize the aggregate in
accepted group and slot order using the same population formula.

Apply length shaping after normalization. For sampled length `L_i`, horizon
`H` and buffer `B` in `0..=H`, use checked integer
`over = clamp(L_i - (H - B), 0, B)`. The ramp is literal +0 for `B == 0`
or `over == 0`. Otherwise use `neg(mul(lambda_len, div(f32(over), f32(B))))`.
The thought-cycle halt uses the same ramp. Start each action's advantage with
`add(normalized_i, ramp_i)`, then add each covering GSSPO span's delta in its
original array order. The half-open ranges index emitted actions before packing
and must satisfy `start < end <= L_i`. Overlaps add.

## GS-CISPO objective and k3 KL

Use T2 RNE, signed DAZ/FTZ and canonical NaN, without contraction or
reassociation. Each expression below denotes the stated reference or mirrored
tensor operation. Include only the packed actions in the fixed-tree reduction.

```text
d_it = sub(lp_theta_it, lp_q_it)
mean_i = div(tree_sum(d_i), f32(n_i))
w_i = stopgrad(min(max(exp_f32(mean_i), sub(1, eps_low)), add(1, eps_high)))
a_it = mul(w_i, A_it)
p_it = neg(mul(a_it, lp_theta_it))
inv_N = div(1, f32(N))
loss = mul(tree_sum(terms), inv_N)
```

Require finite log probabilities, differences and means. Exponential overflow
or underflow from a finite mean clips at the corresponding bound. Detach
`A`, `w`, behavior and reference. With zero KL coefficient use `term = p`
directly and bypass detached reference and KL. With positive KL coefficient,
materialize finite same-temperature detached-base log probabilities once per
cohort under `DetachedRefGuard::enter_online` (requiring an installed adapter
and enforcing `ExecMode::Exact`) and use
`term = add(p, mul(beta_kl, k3))`.

```text
x = sub(lp_ref, lp_theta)
k3 = mul(mul(x, x), P(x))               # abs(x) <= 1/8
k3 = sub(sub(exp_f32(x), 1), x)         # abs(x) > 1/8
```

Evaluate `P` by Horner from `div(1, 8!)` down to `div(1, 2!)` with
separate multiply and add. Mask inactive polynomial and exponential inputs to
+0 before evaluating both branches in a tensor graph. Reject active overflow
and non-finite intermediates. The unified head cotangent is
`g_nll = neg(dL/dlp_theta)`, with `dL/dlp_theta = neg(mul(inv_N, a_it))` when
KL is off. Differentiate the selected scalar graph and pass the cotangent
one-prefix-at-a-time through the stock chunked head VJP (`tempered_target_nlls`
/ `ScoreTail::TemperedNll`) with temperature division inside that VJP, folding
evaluated leaf gradients in slot-then-position emission order. Keep the original
casts, chunking and leaf fold order. Run all `U` updates in a cohort against a
cloned candidate adapter and optimizer, verifying finite candidate parameters,
AdamW moments, and gradient norm before atomically committing the adapter,
optimizer, and `next_example_idx`.

## GS-CISPO drift and replay

Independently score the initial learner before update one. Use
`d0 = sub(lp_q, lp_t2_init)`,
`kl_t1_t2_est = mul(tree_sum(d0), div(1, N))` and
`p99_abs_logp_drift = sort(abs(d0))[N - floor(N / 100) - 1]`. Exact requires
matching sampled log-probability bits and literal `0x00000000` for both drift
metrics even with telemetry disabled. GS-CISPO, k3, GDPO and GSSPO use 0 ULP
CPU-to-GPU tolerance. Publish the drift values, `N`, temperature, schedule
and attempt/discard counts once after a successful cohort commit.

Checkpoints store only whole cohorts. The optional v1 `rl_objective` binds the
parameters, schedule, stop IDs, RNG version, reward weights and canonical reward
argv digest into `checkpoint_id` after `preference_objective` and before
`nb_lora_basis_sha256` (`src/lora/checkpoint/identity.rs:111-113`), and is
exclusive with `preference_objective`, `ema`, `nb_lora`, `train_plan`,
`riemannion`, and `peft_experts` (requiring `peft_type == "LORA"`, `adamw`,
`batch == 1`, `accum == 1`, `completed_steps == dropout_step`, and
`epoch == next_example_idx / dataset_len`). The dataset digest binds ordered
effective judge-visible prompt IDs and encoded tokens; without tensor mappings,
GGUF checkpoints bind all split shards in the model digest
(`rustymetal.rl-trainer.model.gguf.v1`) and only the primary (first) shard in
the tokenizer digest (`rustymetal.rl-trainer.tokenizer.gguf.v1`,
`src/lora/train_probe/rollout_header.rs:224-250`). The committed cursor counts
attempted groups including discards. Resume requires `completed_steps % U == 0`,
`total_steps % U == 0`, `total_steps <= u32::MAX`, and a cursor from
`completed_cohorts` through `completed_cohorts * max_group_attempts`. Resume
also requires the same reward function. `lora-train` and `dpo-train` refuse
checkpoints with `rl_objective`, and `rl-train` refuses checkpoints without it.
Legacy states omit the RL objective with zero manifest and hash bytes
contributed by that field.

## PRIME implicit PRM

Score the frozen PRM and the detached base on each accepted completion at unit
temperature, with dropout and tracing disabled and the cacheless Exact trunk's
fast branches explicitly disabled (`DetachedRefGuard::enter_prime` forces and
restores `ExecMode::Exact`, `MatmulImpl::Exact`, and `AttnImpl::Exact`). Use
positions starting at zero. Select only the causal predecessor of each retained
action, including sampled EOS and pad IDs. Apply final norm and the stock Exact
head and HeadPost before the F32 shifted log-softmax. Evaluate and release the
head graph in chunks of at most 128 selected rows (`LOSS_CHUNK_ROWS`). Behavior
rollout settings do not control this score path. Live `RlTrainer` training runs
only the frozen PRM and detached base sequentially (`score_prm_and_base`); the
3-role `SequenceBank` batched triplet (`hidden_exact_triplet`,
`lora/bank/sequence.rs`) is qualified against independent Exact passes at 0 ULP.

Each active projection uses the stock [Exact LoRA operation order](fp-contract/lora.md#lora-rustymetallora)
at its true rank. An absent target or a zero route preserves the original base
bits, including signed zero and NaN payload. An active zero-scale projection
still runs the stock arithmetic. A batched route must preserve every checked
intermediate and selected score bit relative to independent Exact passes.

Admission (`PrmInput`, `VerifiedPeft`) requires plain LoRA provenance
(`peft_type == "LORA"`, refusing DoRA, `modules_to_save`, expert targets,
NB-LoRA, WSP patch digests, split GGUF, and WSP-mutated base models), matching
base/tokenizer digests, and verified input stamps before mapping. After DAPO
admission, GDPO normalization, length shaping and span additions, compose each
retained token's advantage with three separate F32 operations.

```text
d = sub(logp_prm, logp_base)
r_phi = mul(prm_beta, d)
A_prime = add(A_after_spans, r_phi)
```

Use T2 RNE, signed DAZ/FTZ and canonical arithmetic NaN with no contraction or
reassociation. Reject non-finite scores, differences, rewards and composed
advantages before updating. Use `A_prime` before applying the detached sequence
weight. Freeze it across the entire cohort without renormalizing. Exact
comparisons use 0 ULP. The optional v1 `rl_objective.prm` binds strictly four
fields (`adapter_config_sha256`, `adapter_model_sha256`, exact `beta_bits`, and
`score_contract = "prime-token-v1"`) into the checkpoint.
