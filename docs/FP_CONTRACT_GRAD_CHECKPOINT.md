# FP Contract — Activation Checkpointing, Chunked Attention VJP, GeGLU VJP, Sequential DPO

Companion to [FP_CONTRACT.md](FP_CONTRACT.md) ("Autodiff", "LoRA"),
[FP_CONTRACT_CHUNKED_LOSS.md](FP_CONTRACT_CHUNKED_LOSS.md), [FP_CONTRACT_DPO.md](FP_CONTRACT_DPO.md),
and [FP_CONTRACT_GEMMA4.md](FP_CONTRACT_GEMMA4.md).

This file pins four reverse-mode schedules that bound training peak memory without adding any new
elementwise arithmetic:

1. Per-`N`-layer activation checkpointing (`LlamaModel::checkpoint_every`).
2. Query-row chunked exact `Prim::Attention` VJP (`ATTN_BWD_CHUNK_ROWS = 256`).
3. Explicit `geglu` custom VJP (`gemma4::geglu`).
4. Sequential DPO pair backward (`dpo::loss::pair_nll_sums`).

It also records the pinned numerical expectation for gradient accumulation (`4x1` vs `1x4`,
Addendum #6).

## 1. Per-`N`-Layer Activation Checkpointing

`LlamaModel::checkpoint_every` (`0` = disabled) is read by the three training decoder loops:
Gemma 4 (`gemma4.rs`), Muse-Glimmer (`muse.rs`), and the generic `LlamaModel::hidden` path
(`nn/model.rs`). It is active only when all of the following hold:

- the forward runs **without a KV cache** (`cache.is_none()`, i.e. a training forward);
- reverse-mode autodiff is tracing (`grad::is_tracing()`, so inference never pays for it);
- `checkpoint_every > 0`;
- the model has an installed adapter (`model.adapter.is_some()` — chunks register only adapter
  leaves, so a base-weight gradient would otherwise be dropped);
- the model's adapter is the model-owned one (`ActiveAdapter::Model`/`None`, never
  `ActiveAdapter::Shared` — a shared/override adapter has no checkpoint leaf map);
- for Gemma 4 and Muse-Glimmer: no residual tap (`tap.is_none()`); for the generic loop:
  no `nanbeige` loop and `n == self.layers.len()`.

When active, the decoder layers `0..n` (or `0..=stop_at` for a tapped forward) are processed in
contiguous groups `[lo, hi)` with `hi = min(lo + N, n)`:

1. **Forward chunk.** A chunk helper (`gemma4_layer`, `muse_layer`, `generic_layer`) runs the
   unchanged layer graph for `i in lo..hi` on the chunk input residual `x_in`, producing `x_out`.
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
3. **Custom VJP registration.** `grad::register_custom_vjp(&x_out, [x_in, leaves...], rule)` is
   registered while tracing. `rule(g, active)`:
   - if no input is active (`active` contains none of the captured inputs' ids) it returns all
     `None` — the chunk did not contribute to the loss;
   - otherwise it restores the captured **Philox `DropoutCtx`** (`DropoutCtx::snapshot()` at
     registration time, `DropoutCtx::restore()` at replay time), replays the chunk with
     `grad::vjp(|p| Ok(vec![replay(p[0])]), &captured_inputs, &[g])`, and returns every cotangent.

**Precondition — `ExecMode::Exact`.** Reverse-mode autodiff only runs under `ExecMode::Exact`:
every fast-domain prim returns `Error::Unsupported("autodiff requires ExecMode::Exact (T2)")`
(`grad.rs`), so the checkpointed graph never mixes with fast-domain fusions. `replay_snapshot`
also clears `checkpoint_every` to `0` defensively (replays are forward-only, never traced).

**Root order (deepest-layer-first).** `eval::order::depth_first` pops `roots[0]` first, so the
trainers pass gradient and parameter-update roots to `crate::eval` in **reverse** order —
`new_lora.iter().rev().chain(new_saved_masters.iter().rev()).chain(new_model_ws.iter().rev())`
and `next.grads.iter().rev()` in `LoraTrainer::{update, accumulate}` and
`DpoTrainer::{update, accumulate_inner}`. Root order changes only evaluation order, never a bit
(no arithmetic is reordered): each layer's checkpoint replay is evaluated and its replayed
activations freed before the next layer's replay begins, instead of DFS visiting layer `0` first
and keeping all `L` layers' replayed inputs and cotangents live simultaneously.

**0-ULP invariant.** `checkpoint_every = 1` and `2` produce bit-identical loss and gradients to
`checkpoint_every = 0` (GPU and CPU, `dropout = 0.0` and `dropout > 0.0`). Because the chunk replay
builds the exact same op graph with the same `Prim::Random` keys (the Philox context is restored
around graph construction, so every dropout mask is drawn from the same `(seed, layer, module, step,
micro_batch)` key), the inner `vjp` sees the same deterministic DFS order restricted to the chunk.
Each leaf belongs to exactly one chunk, so its outer accumulation is a direct store (no extra
`-0.0 + 0.0` add). The chunk boundary is an ordinary residual `add`; the cotangent of `x_in`
arrives as the `g` of `x_out` in deterministic chunk order, and summing `x_in`'s in-chunk consumers
happens in the same order as in the unchunked backward.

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
hand-simplified formula. `geglu_graph` is the non-registering forward used inside recomputation so
the inner `vjp` does not re-enter registration.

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

**Sequential trainer backward (`checkpoint_every > 0`).** `DpoTrainer::eval_batch_grad` keeps
only **one** sequence's `L` checkpoint boundaries live at a time:

1. forward-only `pair_nll_sums` (no tracing, no boundaries saved) + `eval(&[&nll_w, &nll_l])`;
2. `value_and_grad` of `terms_from_nlls` with respect to `[nll_w, nll_l]` alone, giving
   `loss_sum`, `(rw, rl)` and the scalar cotangents `(g_w, g_l)` (`F32 [B]` each), `eval`;
3. `vjp` on the chosen side (`side_nll_sums(..., chosen = true)` under dropout slot `mb * 2`) with
   `g_w` -> `grads_w`, evaluated in reversed root order (frees every chosen boundary);
4. `vjp` on the rejected side (dropout slot `mb * 2 + 1`) with `g_l` -> `grads_l`, summed per leaf
   as `l.try_binary(w, Add)` in the same leaf add order as `grad.rs::backward`, evaluated in
   reversed root order, then `widen_saved_grads`.

The same backward/forward arithmetic is run as the joint trace, so loss, rewards and every
gradient stay 0-ULP; only the schedule changes (the two sequences' checkpointed `L`-layer graphs
are never live together). `checkpoint_every = 0` keeps the original joint `value_and_grad`.

**0-ULP invariant.** Row-wise NLLs are bit-identical to the concatenated call because the head
projection, `f32` cast, `log_softmax(-1)`, `take_along_last` and `neg` are row-independent and the
`LOSS_CHUNK_ROWS = 128` chunk boundaries for a sequence shift only when the two sequences are
concatenated (the frozen `lm_head` makes the head-weight fold `need_w = false`). Per-sequence
segments were already summed separately (`sum_segments` on each sequence's own start offset), so
the reduced `nll_w`/`nll_l` are bit-identical. The parameter gradient is the sum over the two
sequences' contributions in the same consumer order (chosen rows then rejected rows), hence
`DpoStepStats` (loss, rewards, wins) and every gradient are 0-ULP bit-identical to the joint
row-concatenated call for **DPO, SimPO, and ORPO**. (Caveat: if a trainer trains `lm_head` itself
and either sequence has `> 128` target rows, the chunked `dW` fold groups chosen rows separately
from rejected rows instead of at the concatenation boundary; the test pins frozen `lm_head`.)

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
- `--low-mem` (buffer pool cap) also implies `checkpoint_every = 1`.
- An explicit `--checkpoint-every N` (including `0`) always wins over the `--grad-checkpoint` /
  `--low-mem` default. Resolution order: `explicit(N)` if seen, else `1` if
  `--grad-checkpoint || --low-mem`, else `0`.
