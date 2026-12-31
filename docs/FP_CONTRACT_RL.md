# Floating-Point Contract for cDPO and VfDPO

The offline objectives and the VfDPO learner use Tier T2 arithmetic. Exact CPU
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
