# Grammar-Constrained Logit Masking and Forced-Token Fast-Forward Contract (`rustymetal::grammar`)

This document pins the Tier T2 (`Device::Gpu == Device::Cpu`, 0-ULP) numerical and deterministic state-machine contract for Pushdown-Automaton (PDA) structured output decoding (`grammar` GBNF, OpenAI `response_format` `json_object` / `json_schema`, and `strict: true` tool-call argument schemas) and Rank 8 forced-token batched fast-forward.

---

## 1. Sign- and NaN-Preserving Token Masking (`Array::try_where`)

Let $L \in \mathbb{R}^{1 \times V}$ (or $[V]$) be the model's unmasked next-token logits widened to `f32` (`L_32 = L.try_astype(Dtype::F32)`), and let $A \subseteq \{0, \dots, V - 1\}$ be the set of token IDs currently accepted by the active grammar PDA state.

1. **Fail-Closed Dead-End Rule:**
   - If $A = \emptyset$ (`allowed_count == 0`), decoding **must** fail closed immediately with `Error::InvalidArgument` (HTTP `400` or `500`), never silently falling back to unmasked logits.
2. **Exact Bitmask Application (`try_where`, never additive `+ (-inf)`):**
   - Construct the boolean keep mask $M \in \{0, 1\}^{1 \times V}$ (`Dtype::U32`, where `M[0, v] = 1` iff $v \in A$ and `0` otherwise) and the scalar negative-infinity constant $N_{-\infty} = -\infty_{\text{f32}}$ (`f32::NEG_INFINITY`).
   - Compute the masked logits via:
     $$\tilde{L}_{32} = \operatorname{where}(M, L_{32}, N_{-\infty})$$
     (`Array::try_where(&keep_u32, &logits_f32, &neg_inf)`).
   - **Why `try_where` is required by contract:** Additive masking (`logits + mask_0_or_neg_inf`) mutates `-0.0 + 0.0 -> +0.0` under IEEE-754 addition and turns `+inf + (-inf)` into `NaN` (which `argmax` / `sample_chain` would propagate instead of rejecting). `try_where` copies the exact 32-bit pattern of every allowed logit untouched and writes canonical `-inf` (`0xff800000`) to every disallowed token on both GPU and CPU.

---

## 2. Sampler Chain Ordering and Coupled RNG Invariance

When grammar masking is active on decode step $s$:

1. **Pre-Sampler Application:** Grammar masking applies **before** `random::sample_chain` (`docs/FP_CONTRACT_SAMPLING_EXT.md`) so repetition/DRY penalties, temperature scaling, Mirostat v2, `top_k`, `top_p`, `min_p`, `typical_p`, `top_n_sigma`, and XTC operate strictly over grammar-legal tokens ($L_v = -\infty$ tokens have zero softmax mass and are excluded from candidate pools).
2. **Philox Step Counter Invariance:** Decode step $s$ (`0`-indexed completion token index) derives its RNG key as `Key::new(seed).fold_in(s as u32)`, identical on GPU and CPU.

---

## 3. Lazy Activation Across Thought Channels and Trigger Prefixes

Reasoning models emit free-form chain-of-thought tokens inside a model-specific thought channel before emitting the structured JSON answer or tool call:

- `ThoughtProtocol::XmlThink`: inside `<think>...</think>` (until `</think>` closes and optional post-close newlines are consumed).
- `ThoughtProtocol::BracketThink`: inside `[THINK]...[/THINK]` (`BRACKET_OPEN` / `BRACKET_CLOSE`); the same `ChannelState::XmlOnly` gate as `XmlThink`, including the optional open-tag preamble and post-close newline strip.
- `ThoughtProtocol::MuseAtem`: inside `assistant to=self<|message|>...<|eot|>` until `assistant to=user<|message|>` begins.
- `ThoughtProtocol::Harmony`: gpt-oss `<|channel|>analysis<|message|>...<|end|>` then `<|channel|>final<|message|>` (or a commentary tool header). A `response_format` grammar (`!harmony_header_grammar`) allowlists the framing ids plus `assistant` / `analysis` / `commentary` / `final` / `json` through `HarmonyAwait` and `HarmonyHeader`, and returns `Some((false, []))` (PDA fully active) on `HarmonyContent`. A tool grammar (`harmony_header_grammar`) returns `None` (PDA dormant) while the channel name starts with `analysis`, and returns `Some((false, []))` inside `HarmonyHeader` once that name is non-empty and does not start with `analysis`.
- `ThoughtProtocol::GemmaChannel`: inside `<|channel>thought\n...<channel|>` until `<channel|>` closes.
- `ThoughtProtocol::Inkling2`: inside `<|message_thought|>...<|end_message|>` until `<|message_model|>` begins.

**Contract Rule:**
- While the stream decoder is inside an active thought channel (or waiting for an explicit trigger prefix such as `<tool_call>`), the grammar PDA remains **dormant** (no logit mask is applied and no PDA transitions occur).
- The instant the thought channel closes into the answer channel (or the trigger prefix completes), the grammar PDA transitions to `Active` and masks every subsequent answer token until the root nonterminal reaches an accepting end state (at which point only EOS / stop tokens — or trailing optional whitespace followed by EOS — are allowed).

---

## 4. Vocabulary Byte Mapping and Fail-Closed JSON Schema / GBNF Subset

1. **Token Byte Mapping:**
   - Every non-special token ID $v \in [0, V)$ maps to its exact decoded byte sequence `tok.decode_bytes(&[v], true)`, while in-band tool delimiter special tokens (`grammar::vocab_trie::IN_BAND_TOOL_TOKENS`: `<tool_call>`, `<|python_tag|>`, Mistral `[TOOL_CALLS]`/`[ARGS]`, Gemma 4 `<|tool_call>`/`<|"|>`, DeepSeek `<｜tool▁call▁begin｜>`, GLM `<arg_key>`, ...) are included via `tok.decode_bytes(&[v], false)` (excluding EOS/control/thought special tokens in `stop_ids` or `<think>`/`</think>`, which are gated separately by PDA accept state and `ThoughtProtocol` channel state).
   - Multi-byte UTF-8 sequences split across BPE tokens advance the byte-level PDA byte-by-byte, permitting partial UTF-8 lead/continuation bytes iff at least one valid completion exists in the PDA language.
   - GBNF `.` matches one Unicode scalar using UTF-8 byte transitions. Stray continuation bytes, overlong encodings, surrogates, and code points above U+10FFFF have no matching transition for `.`.
2. **Supported GBNF & JSON Schema Subset (Fail-Closed):**
   - **GBNF (`grammar`):** Rules `name ::= alt ("|" alt)*`, character classes `[a-z]`, ASCII negated classes `[^"\\]`, quoted literals `"..."`, grouping `(...)`, repetition `*`, `+`, `?`, `{m}`, `{m,}`, `{m,n}`, and a required `root` start rule. The compiler returns `Error::InvalidArgument` for malformed syntax, negated non-ASCII classes, undefined rules, missing `root`, or a `root` with no reachable initial byte or accepting state. Group nesting and each explicitly supplied repetition endpoint are limited to 64. The compiler also limits AST depth to 96 and the emitted PDA to 65,536 instructions.
   - **PDA state limits:** A push beyond the 64-entry nonterminal call-stack limit discards that branch. `GrammarPdaState::step_bytes` returns `Ok(None)` if no branch survives. A DFA state with more than 512 distinct non-accepting PDA configurations returns `Error::Unsupported`. An expansion error leaves the source PDA state usable for other transitions.
   - **JSON Schema (`response_format: {"type": "json_schema", ...}` and `strict: true` tools):**
     - Supported keywords: `type` (`"object"`, `"array"`, `"string"`, `"number"`, `"integer"`, `"boolean"`, `"null"`, or array union of primitives), `properties`, `required`, `additionalProperties` (`false`, `true`, or schema), `items`, `prefixItems` (with `"items": false`), `minItems`, `maxItems`, `enum`, `const`, `anyOf`, `oneOf`, local `$ref`, and `description` / `title` / `$schema` (annotation-only, ignored). Both `anyOf` and `oneOf` compile to a union of 1–16 branches. A value matching multiple `oneOf` branches is accepted by the grammar.
     - The compiler counts schema depth from zero at the root and returns `Error::Unsupported` above depth 32. Non-object, non-boolean nodes and the unsatisfiable `false` schema return `Error::InvalidArgument`.
     - Local `$ref` resolves `#/` paths through object keys, including `$defs` and `definitions`, with `~1` decoded to `/` and `~0` to `~`. An unresolved path or non-string `$ref` returns `Error::InvalidArgument`. External, non-root, and cyclic references return `Error::Unsupported`.
     - The compiler checks `minItems` and `maxItems` only on nodes it compiles as arrays. An untyped node with only these bounds falls through to `json-any`. For array nodes, omitted and JSON `null` values have the same defaults. `minItems` defaults to zero and `maxItems` stays unset. Each supplied non-null bound must be a JSON number written as plain digits that fit in `u64`. A negative sign, fraction, exponent, other JSON type, or `u64` overflow returns `Error::InvalidArgument`. A successfully parsed bound above 32 or `maxItems < minItems` returns `Error::Unsupported`.
     - String bounds `minLength` and `maxLength` take non-negative integers up to 65,536 on
       `"type": "string"`. A maximum below the minimum returns `Error::InvalidArgument`.
     - Numeric bounds `minimum`, `maximum`, `exclusiveMinimum` and `exclusiveMaximum` first
       accept plain integer text that fits in `i64`. The fallback classifies the original decimal or
       exponent text exactly. It refuses a magnitude at or above `2^53` with `Error::Unsupported`.
       On `"type": "integer"`, fractional lower bounds round up and fractional upper bounds round
       down, whether inclusive or exclusive. Integral exclusive bounds step by `+1` for a lower
       bound or `-1` for an upper bound, with `Error::Unsupported` on overflow. The compiler
       intersects the effective intervals and returns `Error::InvalidArgument` if the intersection
       is empty. On `"type": "number"`, endpoints must be exactly integral and exclusivity is
       applied directly to the endpoint. Fractional endpoints return `Error::Unsupported`.
       [Bound compilation](../crates/rustymetal/src/grammar/bounds.rs) ·
       [Exact decimal classification](../crates/rustymetal/src/grammar/decimal_bound.rs)
     - JSON `null` counts as absent for all six string and numeric bound keywords.
       The compiler returns `Error::Unsupported` for non-null occurrences alongside `$ref`,
       `const`, `enum`, `anyOf`, or `oneOf`, and on untyped nodes. The untyped check runs before
       inferring an object from `properties` or `additionalProperties`, or an array from `items`
       or `prefixItems`. The `$ref` check runs before resolving the target. To constrain a
       referenced value, put the bound on the corresponding typed schema at the target.
       For explicit `type` values, including unions, the string branch applies string bounds
       and the `number` and `integer` branches apply numeric bounds. Explicit object, array,
       boolean, and null branches ignore all six keywords.
       [Schema dispatch](../crates/rustymetal/src/grammar/json_schema.rs)
     - Bounded inter-token JSON whitespace (`<= 4` consecutive whitespace bytes between structural tokens) prevents infinite whitespace degeneration.
     - **Fail-Closed Refusal:** A keyword in `UNSUPPORTED_KEYWORDS` (`grammar/json_schema.rs`) that is present and not JSON `null` is **refused upfront** with `Error::Unsupported` / HTTP `400 invalid_request_error` naming the keyword. The live set is `pattern`, `format`, `allOf`, `not`, `if`, `then`, `else`, `patternProperties`, `multipleOf`, `uniqueItems`, `minProperties`, `maxProperties`, `dependentRequired`, `dependentSchemas`, `contains`, `unevaluatedProperties`, `unevaluatedItems`. A JSON `null` value of one of those keywords is ignored.

Serving maps request-time `grammar` and `response_format` compilation errors to HTTP 400 `invalid_request_error`.

The process-wide grammar LRU shares compiled grammars and their memoised DFA transitions.
Cache hits refresh recency, and the LRU inserts a grammar only after its build succeeds. Eviction
leaves existing grammar and PDA state handles usable. GBNF, generic JSON object, plain JSON Schema,
and tag-wrapped JSON Schema use distinct key prefixes. Tag-wrapped schemas also key on the opening
and closing tag bytes and whether the opening tag is optional. JSON Schema keys preserve the
declared `properties` order unless the request pipeline explicitly sorts the tool schema. Composed
grammar keys are structural and order-independent for alternation branches.

A separate 16 MiB FIFO mask cache (`grammar/mask_cache.rs`) keys token legality on the vocabulary
trie identity, the compiled grammar's full interned PDA configuration (including caller stacks),
and the logits vocabulary limit. It stores up to 512 allowed IDs as a sorted list and larger sets
as a bitset (skipping entries whose size exceeds the budget). Cache hits produce the same keep
mask and forced token as a trie walk.

A request-level tool grammar cache (`serve/tools/grammar_cache.rs`) also caches compiled tool
grammars and their `GrammarActivation` by `(vocab_hash, family, choice, parallel, sha256(tools))`
using weak grammar handles (`WeakGrammar`), bounded by the active grammar LRU capacity (with up
to 128 cached vocabulary hashes), so repeated tool-calling requests reuse compiled programs
without extending their lifetime beyond the process-wide LRU.

The cache starts at 64 entries. Starting a decoder engine using the `code` profile sets the shared
capacity to 128 (`set_grammar_cache_cap` clamps to `1..=128`), evicts excess LRU entries, and
attempts to prewarm the built-in JSON object grammar. [Serving profiles](SERVE_REFERENCE.md#serving-profiles)

---

## 5. Forced-Token Batched Fast-Forward (`Rank 8`, 0-ULP Bit-Identical)

Whenever the grammar PDA is `Active` at decode position $p$ and `allowed_tokens` contains **exactly one** token ID $t_0$ (`A = {t_0}`):

1. For finite model logits (`logits[t_0]` finite), every valid sampler (`temperature == 0` greedy or `temperature > 0` stochastic with `min_keep <= 1` over 1 finite logit and $V - 1$ `-inf` logits) deterministically selects $t_0$ with probability $1$, regardless of the model's logit values at position $p$ (when `params.mirostat == 2`, $\mu$ updates from the target token's surprise $-\log_2 p(t_0) = 0$ after masking, i.e., $\mu \leftarrow \mu - \eta (0 - \tau) = \mu + \eta \tau$, also independent of finite unmasked logits).
2. Advancing the PDA on $t_0$ may yield another singleton $A_1 = \{t_1\}$, forming a deterministic forced chain $[t_0, t_1, \dots, t_{k-1}]$ of length $1 \le k \le K_{\text{ff}}$ (capped at $K_{\text{ff}} = 32$ and remaining `max_new` / stop-string bounds).
3. Evaluating `[sampled_prev, t_0, ..., t_{k-1}]` in **one** batched `model.forward(&batch_tokens, &mut cache, true)` call (while recording `sampler.accept(t_j)` and streaming each token through `TokenStreamDecoder`) updates the KV / recurrent states and produces the post-$t_{k-1}$ logits with **0-ULP identical bits** to $k$ sequential single-token `model.forward` calls (guaranteed by causal masking + Tier T2 `M`-invariant single-chain `matmul` / `seg_dot` / `GatedDeltaRule` / `QsaAttention` definitions).

4. The server's ragged batch path uses `forward_batch_tokens_selected`. A slot flagged for
   last-row output forwards its full span through the decoder and passes only the last hidden
   row to the final norm and `lm_head` on supported paths. The single-slot speculative path
   and per-slot fallback pass the same `last_only` selection through to `LlamaModel::forward`.

## Serving loop guard

With the serve loop guard disabled or monitoring without a trigger, token IDs,
logit bits (0 ULP), per-step RNG keys, GPU batch sampling and MTP verification
are identical to the unguarded path on the same executor. The guard observes
only committed tokens and consumes no RNG of its own. In particular, a
verified tail after the trigger token must be discarded before emission.

The guard rounds the answer-reserve cutoff down from `max_new * close_ratio`.
Explicit Anthropic thinking budgets take priority over an effort ceiling, and
both are capped by that cutoff. For budgets of at least 128 output tokens, the
low and minimal effort floors are 64 tokens and the medium, high and max
floors are 128 tokens, subject to the cutoff. Forced close is disabled for
`max_new < 32`.

The guard evaluates thought triggers in fixed priority order while in `Monitoring` inside an active thought channel: `ThoughtCycle` (body tokens only; an opener starts the channel, clears the cycle ring, and counts toward the reserve without consuming thought budget) > `EffortBudget` (`has_explicit_effort_ceiling && thought_tokens >= ceiling`) > `MaxTokensReserve` (`completion_tokens >= reserve_ceiling`). When `grammar_engaged` is `true`, counter updates (`completion_tokens`, `thought_tokens`), cycle-ring updates/clears, and trigger-candidate evaluation still run, while trigger reporting and the phase transition are suppressed. The next eligible token observed with grammar dormant is evaluated using the accumulated state.

A queued protocol close is forced only while the answer-start grammar is
dormant. If remaining `max_new` tokens cannot fit `close_seq`, `close_run`
replaces the queue with `hard_stop_id` (falling back to the first close token)
and ends the turn via `finish_on_eos` rather than emitting a partial close.
Protocol close tokens leave Mirostat v2 `mu` unchanged, both when
drained one at a time and when emitted in a forced run. They still enter
sampler history as committed tokens. Grammar singleton tokens continue to
update `mu` with `add(mu, mul(eta, tau))` in the reference operation order.

When homogeneous `[B, 1]` CUDA graph-capture decode is active
(`graph_capture_decode_active()`, which requires both
`cuda_graph_decode_enabled()` and `cuda_static_scb_decode_encoder_available()`;
live capture remains disabled at this revision because
`cuda_static_scb_decode_encoder_available()` returns `false`), an eligible short
protocol close (`1..=8` tokens, `MAX_CAPTURE_FORCED_CLOSE_LEN = 8`,
`!eager_close_latched`) causes `close_run_for_decode` to return empty so bulk
`forced_run` appends are suppressed on the trigger step. Serving then selects
the single queue head per step via `ActiveJob::select_token` →
`forced_run(trie, 1)` → `close_run` (preserving remaining `max_new` hard-stop
replacement with `hard_stop_id` or the front close token) and advances the queue
in `emit_verified_token` via `accept_close` (calling `finish_on_eos` on hard
stop). On `--paged-kv`, the paged schedulers cap any additional planned
`forced_run_with_capture` length at `cap.saturating_sub(1)` when
`max_swa_append_tokens()` is set, accounting for the token already selected on
that step. A protocol close longer than 8 tokens latches
`eager_close_latched = true` at trigger time, preventing capture until the close
queue empties (including once the remaining tail shrinks to `<= 8` tokens); in
`classify_decode_step`, `GraphBoundaryReason::LoopGuardLongClose` applies when
earlier classifier branches (`DynamicNtkRope`, `H11RaggedOrUnsupported`) do not
match first. The 8-token threshold never truncates the close sequence, while
ordinary `max_new` hard-stop replacement still applies.

After the close drains, thought-open token IDs defined by that protocol
receive a negative-infinity logit before sampling via bit-preserving
`Array::try_write_slice` (or direct slice assignment on host-masked/sparse
grammar rows). Permissible logits retain
their exact bits. CPU sampling and GPU presampling validate the selected ID
before recording or emission. An exhausted row fails the slot with a sampling
error. While opener bans are active, each grammar singleton is checked against
its evaluated logit row before emission, even when the scheduler could batch
the forced run. A singleton with a negative-infinity logit fails before
emission or a Mirostat update. Grammar consumes the first answer token with
its ordinary PDA state.
