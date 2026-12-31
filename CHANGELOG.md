# Changelog

All notable changes to rustymetal. Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). The
project is pre-1.0: a minor version may change flags and the Rust API (the C ABI only grows).

## [Unreleased]

## [0.5.5] - 2026-12-31

### Added

- Verified v0.5.5 M3 Ultra 14-model benchmark matrix (`cd22230b` vs `llama-bench b13368`: `14/14 ok`, zero `rx_error`, `6/14 >= 1.00x tg64`, `12/14 >= 0.90x`, `7/14 >= 1.00x pp4096`, `14/14 >= 0.90x`, zero regressions `> 3.3%` across all 56 cells vs v0.5.4) published in `README.md` and `site/leaderboard/` feeds.
- Detached PRIME implicit PRM token rewards for GS-CISPO (`rustymetal rl-train --prm-adapter`,
  `--prm-beta`, `dpo::rl::prime`, `rl_objective.prm`, `lora::io::verified`, `lora::bank::sequence`,
  `checkpoint::score_only`, `filemap::verified_inputs`, `examples/bench_prime_prefill.rs`):
  - Adds `PrmInput`, `PrmBudget`, `FrozenPrm`, and `RlTrainer::set_prm` to compose detached
    unit-temperature Exact token rewards `A_prime = add(A_after_spans, mul(prm_beta, sub(logp_prm, logp_base)))`
    (T2 RNE, signed DAZ/FTZ, canonical NaN, no contraction/reassociation) after DAPO admission,
    GDPO normalization, overlong shaping, and GSSPO span deltas and before detached sequence
    weighting, frozen across all `U` cohort updates with pre-update non-finite rollback.
  - Enforces pre-mapping provenance and verified-input admission (`VerifiedPeft`, `filemap::with_verified_inputs`,
    pinned HF dtype probes): requires plain LoRA PEFT (`adapter_config.json`, `adapter_model.safetensors`,
    and native `trainer_state.json`, no optimizer file) matching base and tokenizer digests; refuses
    DoRA, `modules_to_save`, expert targets, NB-LoRA, WSP patch digests/mutated bases, split GGUF,
    and output/`--telemetry-jsonl` path aliases; reports sequential/candidate-batched/host-staging
    preflight peaks (`unavailable` on hard per-buffer overflow, checking Metal limits on CPU runs).
  - Binds optional v1 `rl_objective.prm` (`PrmIdentity`: `adapter_config_sha256`,
    `adapter_model_sha256`, `beta_bits`, `score_contract = "prime-token-v1"`) into `checkpoint_id`
    (supporting relocated PRM directories with matching PEFT hashes and canonical resume refusal
    classification) and qualifies `SequenceBank` / `hidden_exact_triplet` against independent Exact
    passes at `0 ULP` (including Q8_0 Exact trunk and selected-head tiled dispatch) while live
    training runs sequential PRM + base scoring via `DetachedRefGuard::enter_prime` and chunked
    128-row `lora::detached_logps`.
    [PRIME contract](docs/FP_CONTRACT_RL.md#prime-implicit-prm) ·
    [LoRA resume contract](docs/FP_CONTRACT_LORA_RESUME.md) ·
    [CLI reference](docs/CLI_REFERENCE.md#gs-cispo-with-a-local-reward-daemon)

- Context-free, zero-`mmap` `rustymetal check` diagnostics, pure-value CUDA SM capability matrix,
  WDDM/Linux/Metal VRAM budgeting, Sushi multi-shard pack verification, inline MTP squeeze
  advisor, and fail-open load-refusal / MLA-bypass diagnostic hooks
  (`cuda-check-s1`; `crates/metal/src/{checkpoint_dir*,win32_dir_abi,iokit_probe,diag_hook,device,host*,linux_stub,cuda/{caps,device,ffi,mod}}.rs`,
  `crates/rustymetal/src/{bin/cli/check,preflight/{mod,drafter_budget,check,check/{device,headers,hook,inventory,kv,kv_topology,mtp_aux,render,sushi}},gguf/{scale,split},kvcache/tq4/load,offload/cli/kv_load,serve/{loader/admission,router}}.rs`,
  `crates/rustymetal/examples/{generate/main,serve/{args,main,paged_startup}}.rs`):
  - Adds `rustymetal check` (`-m`/`--model` or positional `<path>`, `--device auto|metal|sm_90|sm_100|sm_120`,
    `-c`/`--ctx-size`/`--ctx N` defaulting to `32768`, `--kv-quant`, `--json` RFC 8259 schema v1,
    exit codes `0`/`1`/`2`) with `0` `mmap`s, `0` `MTLDevice`/`CUcontext` initializations, and zero
    Layers 2–6 config/env/profile reads.
  - Adds `metal::host::probe::{CudaArchCaps, CudaMmaFamily, CudaRouteKind, CudaFloorStatus, ModeRoutePolicy, DeviceProbeProps}`
    and context-free `Device::probe_props` (IOKit on macOS, `cuDevice*` metadata queries on CUDA):
    models `sm_80..=89`, `sm_90`/`sm_90a` (`wgmma`), `sm_100`/`sm_100a` (`tcgen05`, `256 KiB`
    TMEM/CTA), and `sm_120`/`sm_120a` (`mma.sync` — never a superset of `sm_90`/`sm_100`),
    enforces `ModeRoutePolicy::ExactFirewall` for T2, and checks driver/PTX floors
    (`E_CUDA_PTX_FLOOR`).
  - Adds pinned-directory `CheckpointDir` inspection (`O_NOFOLLOW` on Unix; Win32 `ReOpenFile` with
    `FILE_FLAG_BACKUP_SEMANTICS` on Windows), strict split-GGUF & NVFP4 companion `.scale` header
    checks (`check_nvfp4_scale_header`, `E_MISSING_SCALE_TENSOR`), Sushi pack `.sushi-pull.json` /
    `.pull-incomplete` / `loop/` validation (excluding host-only `ngram-*`/`engram*` shards from
    GPU `weight_bytes`), integer VRAM reserves (WDDM `14%` clamped `1536..=4096 MiB`, Linux CUDA
    `5%` clamped `512..=2048 MiB`, `512 MiB` scratch), checked inline MTP auxiliary residency
    (including MLA doubling and GLM-5 DSA indexer projections) + `check_vram_squeeze`
    (`E_DRAFTER_VRAM_SQUEEZE`), and a shared re-entry-guarded fail-open single-line stderr hook
    (`metal::host::diag_hook`, `preflight::check::hook`) wired into `generate`, standalone/routed
    `serve`, and `resolve_kv_config_with_notice` (`W_KV_MLA_BYPASS`).
    [CLI reference](docs/CLI_REFERENCE.md#90-rustymetal-check) ·
    [TQ4 / MLA bypass contract](docs/FP_CONTRACT_TQ4.md#7-slice-3-cli--serve-wiring-load-time-policy-mla-auto-bypass--draftmtp-isolation)
- Cohort GS-CISPO RL training (`rustymetal rl-train` / `rl_train` / `rl`, `dpo::rl`), local JSONL
  reward daemon with cross-OS process-tree teardown (`metal::sys_process::ProcessGroupChild`), v1
  `rl_objective` checkpoint binding, and concrete input + symlink-hop output-alias protection
  (`crates/metal/src/sys_process/`, `crates/rustymetal/src/dpo/rl/`,
  `crates/rustymetal/src/lora/{batch/head_scores,checkpoint/{rl_objective,identity,load,mod,riemannion_schema,schema/codec},telemetry/jsonl,train_probe/rollout_header}.rs`,
  `crates/rustymetal/src/serve/loop_guard/cycle.rs`,
  `crates/rustymetal/examples/{rl_train,rl_train_support/{args,mod,observer,paths,preflight,run}}.rs`):
  - Adds `RlTrainer` and `rustymetal rl-train` for resident plain LoRA on fixed-RoPE dense HF and
    GGUF Llama, Qwen2, and Qwen3 models with a frozen head: detached sequence-ratio GS-CISPO
    (`--gspo-eps-low 0.005`, `--gspo-eps-high 0.01`, `--cispo-eps-high` refused), optional
    same-temperature detached-base `k3` KL (`--kl-coef`, `--allow-base-ref`,
    `DetachedRefGuard::enter_online` enforcing `ExecMode::Exact`, Horner polynomial `|x| <= 1/8`
    and masked exponential branches), DAPO zero-variance group filtering (`--group-size`,
    `--updates-per-cohort`, `--max-group-attempts`), GDPO multi-component standardization
    (`--component-weight KEY=W`, up to 64 unique keys in ascending UTF-8 order), overlong linear
    ramp (`--overlong-buffer`, `--overlong-penalty`), GSSPO ordered token-span deltas (up to 1,024
    per rollout), `ThoughtCycleObserver` XML `<think>` cycle halts (`finish="loop_guard"`), and
    one-prefix-at-a-time Exact VJP replay through `tempered_target_nlls` (`ScoreTail::TemperedNll`)
    with transactional cohort commits and `0-ULP` CPU/GPU parity (`exact-cacheless-prefix-v1` or
    macOS GPU `fast-native-kv-v1`).
  - Adds strict bounded JSONL local reward transport (`--reward-cmd`, `--reward-arg`,
    `--reward-timeout-ms 100..=600000`, `4 MiB` request/response caps, 2 transport retries at
    `250 ms` / `1000 ms` backoff, immediate failure on `NotFound`/`PermissionDenied`, direct argv
    rejecting shell metacharacters) backed by zero-dep Unix/Windows `ProcessGroupChild` deadline
    I/O and cancellable bounded stderr draining.
  - Persists optional v1 `trainer_state.json["rl_objective"]` bound into `checkpoint_id` after
    `preference_objective` and before `nb_lora_basis_sha256` (with cross-trainer refusal across
    `lora-train`/`dpo-train`/`rl-train`, whole-cohort cursor checks, effective prompt-ID +
    split-GGUF zero-mapping digests, cohort `opt_step` JSONL telemetry, and pre-mapping concrete
    input + traversed symlink-hop output-alias guards up to 40 hops).
    [GS-CISPO contract](docs/FP_CONTRACT_RL.md#gs-cispo-rollout-cohorts) ·
    [LoRA resume contract](docs/FP_CONTRACT_LORA_RESUME.md) ·
    [CLI reference](docs/CLI_REFERENCE.md#gs-cispo-with-a-local-reward-daemon)

- CUDA stream graph capture & replay, `DecodeArena`, `LoopGuard` capture drain, registered-slab
  `io_uring`, 2-deep async H2D ring pipelining, and optional `cuFile` GPUDirect Storage
  (CUDA Slice S5b; `crates/metal/src/cuda/{buffer/host,capture_state,command,command/encoder,gds,graph,slot}.rs`,
  `crates/metal/src/host_scatter/{linux_uring,linux_uring_wave,slab_lease}.rs`,
  `crates/rustymetal/src/eval/{cuda_graph,decode_arena,graph_capture_ops,graph_exec}.rs`,
  `crates/rustymetal/src/serve/{graph_decode,loop_guard/capture}.rs`,
  `crates/rustymetal/src/transport/{ring,staged,ticket,tmpfs,uma}.rs`):
  - Enables `CommandQueue::begin_capture(CaptureMode::ThreadLocal)` → `!Send + !Sync` RAII
    `CaptureGuard::end_capture` → `CudaGraph::instantiate` → `CudaGraphExec`
    (`CaptureMode::{Global, Relaxed}` fail closed with `Error::Unsupported`), guarded by
    `ContextAdmission` → `StreamGate` lock ordering, thread-local `CAPTURE_NO_ALLOC` checks across
    buffer allocation/sync/I/O, shared `BufferFlags` (`non_recyclable` / `poisoned` latches),
    deduplicated `GraphRetained` owner retention, isolated `CudaGraphExec` `last_launch_event` drop
    teardown with `drain_or_leak` fallback, and `metal::cuda::pinned_host_live_bytes()` tracking for
    `PinnedHostBuf` allocations.
  - Adds fixed-address power-of-two (`1..=16`) `DecodeArena` (`1,152 B` 2-slot pinned
    `StepControlBlock` staging), 8-entry LRU `DecodeGraphCache` / `DecodeGraphExecutor`, zero-alloc
    Phase A/B `PreparedCaptureOp` graph capture (`eval_capture_graph`), `LoraBankStep::with_control_array`
    fixed-bucket capture topology, live contiguous/paged `serve::graph_decode` planning
    (`H5`/`H8`/`H10`/`H11`/dynamic-NTK/legacy-adapter/mixed-`loop_depth` boundaries, gating live
    model-level `[B, 1]` graph replay on `cuda-s5a` `REQUIRED_CUDA_GRAPH_PIPELINES` and
    `cuda_static_scb_decode_encoder_available`), and `[B, 1]` `LoopGuard` capture close draining
    (`1..=8` tokens suppress bulk `forced_run` via `close_run_for_decode` and step 1-per-tick
    through `select_token` / `forced_run(trie, 1)` + `accept_close`; `> 8` latches
    `eager_close_latched` eager bypass).
  - Wires `StagedPinnedRingTransport` registered slabs (`PinnedHostSlab` / `AlignedBounceSlab`) into
    `IoUringScatter::with_registered_slabs` (`MAX_REGISTERED_SQE_BYTES = 4 MiB`,
    `MAX_REGISTERED_QD = 32`, `IoUringRead` / `PreadFallback(RegisteredSlabSet)` downgrade, slot
    quarantine, and `MAX_COMPAT_BATCH_BUDGET_BYTES = 64 MiB` compat cap), full-slab outward-`4 KiB`
    verbatim chunking with 2-deep (`RING_SLOTS - 1`) deadlock-free async H2D `RegisteredSlabTransfer`
    pipelining, and optional lazy-loaded Linux `libcufile.so.0` GPUDirect Storage
    (`metal::cuda::gds::GdsController`, buffer-before-handle deregistration, warning-once permanent
    disable latch, and full-range replay through `StagedPinnedRing`).
    [Developer setup](docs/developing.md#linux-cpu-builds) ·
    [Mapped weights & transport](docs/MAPPED_WEIGHTS.md#weight-transport-substrate-rustymetaltransport) ·
    [Loop-guard contract](docs/FP_CONTRACT_GRAMMAR_MASK.md#serving-loop-guard)
- Pure-Rust `C0` Sushi STQ reference decoder and stock Bento `0-ULP` fixtures (`convert-s3b`;
  `crates/reference/src/transcode.rs`,
  `crates/reference/src/transcode/stq{,.rs,/{tables{,.rs,/data.rs},unpack{,.rs,/names.rs},tests{,.rs,/{digest,layout}/tests.rs}}}`,
  `crates/reference/tests/fixtures/transcode/stq/`):
  - Adds `reference::transcode::stq` (`StqDecoder`, `#![deny(unsafe_code)]`, zero external crates,
    zero runtime file I/O, zero GPU): strict five-table codebook admission (`spec1-w15`,
    `spec1-w16`, `pair1-w16-v1`, `pair1-w18-v3` with mandatory Pack-scope dual config/shard table
    and digest verification, and Standalone-only `pair1-v2` with `W16`/`W18`/`16+18` window rules
    and canonical SHA-256-8 digests), direct zero-copy `Pack` (`.trellis`) and `PairMajor`
    (`.trellis_pm`, including off-16KiB-page `Backed` views) addressing, `0 B`-LUT circular
    bit-ring unpack + exact `i128` dyadic binary16 `D(T)` decode (`reference::ops::half`), ordered
    F32 `H128` (`ops::ieee::{add, mul}`, input axis then output axis) with folded
    `suh[i] * svh[o]` scaling applied last, bounded `<= 72 KiB` per-tile scratch (`67,072 B`) and
    atomic `<= 64 MiB` `try_decode_out_strip` streaming, strict `__pad__.*` / routed MoE stem-identity
    / Mistral-5 `pair1_meta` / standalone `orig_shape` metadata helpers, and 5 pinned
    `TranscodeError` STQ variants (`UnsupportedStqCodebook`, `StqCodebookTableMismatch`,
    `InvalidStqTensorLayout`, `UnsupportedSeparateStqGlobalScale`,
    `NonFiniteDecodedWeightOrScale`).
  - Verified at `0-ULP` raw F32 bit equality (including `-0.0`) against frozen stock
    `beamivalice/sushi@0a692570` (`bento dequant --dtype f32`, MIT; attributed in
    [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)) golden captures and `195` exhaustive `2^W`
    codebook state sweeps (`exact_killer` and `layout_killer`).
    [STQ contract](docs/FP_CONTRACT_STQ.md) ·
    [Quantisation transcode contract](docs/fp-contract/quant.md#quantisation-transcode-codecs-and-fidelity-proofs-referencetranscode) ·
    [FP contract](docs/FP_CONTRACT.md)
- Exact cDPO (`--loss cdpo`) and the online VfDPO bridge (`--loss vfdpo`) with SAC & Riemannion
  integration and case-variant ref-cache destination guards
  (`crates/rustymetal/src/dpo/{ref_eligibility,vfdpo/{mod,rollout,bellman},trainer/{accumulation,vfdpo_step,mod},objective,loss,ref_cache/mod}.rs`,
  `crates/rustymetal/src/lora/{batch/head_scores,checkpoint/{preference_objective,preference_objective/rollout,load,mod},merge/training_memory,telemetry/{jsonl,paths}}.rs`,
  `crates/rustymetal/src/nn/training_checkpoint.rs`,
  `crates/rustymetal/examples/{dpo_train,dpo_train_support/{objective_args,rollout_args,rollout_setup,refs,setup,mod}}.rs`):
  - Adds `--loss cdpo` (DPO pair log-ratio with smoothed BCE, default `beta = 0.1`,
    `label_smoothing = 0.1`, live/cached detached-base or cached attached-init reference with
    step-0 `check_attached_step0` `<= 5e-3` verification) and `--loss vfdpo` (offline smoothed DPO,
    default `beta = 0.02`, `label_smoothing = +0.0`, detached-base v1 ref cache required, plus
    online Bellman residual penalty with `--vfdpo-alpha` `0.04`, `--rollouts-per-step` `1..=2`,
    `--rollout-max-tokens` `32`, `--rollout-temp` `1.0`, `--rollout-seed` `0`, and `--exact-rollouts`
    on resident plain LoRA fixed-RoPE Llama/Qwen2/Qwen3 models with a frozen head).
  - Supports `exact-cacheless-prefix-v1` (Exact GPU/CPU `0-ULP` parity, `kl_t1_t2_est == +0.0` and
    `p99_abs_logp_drift == +0.0` enforced before commit) and `fast-native-kv-v1` (macOS GPU default:
    `FastRolloutGuard` with `T1ThresholdsGuard`, M5 tensor ops disabled via
    `M5TensorOverrideGuard::disable()`, and suspended checkpointing including SAC, restored before
    Exact learner/reference scoring and one-prefix-at-a-time Bellman VJP), integrates with `--sac`
    and `--optimizer riemannion`, emits `kl_t1_t2_est`, `p99_abs_logp_drift`, `N`, `T`, and
    `schedule` on committed VfDPO `opt_step` telemetry records, binds `cdpo` (`2u8`) and `vfdpo`
    (`3u8` + rollout spec and `Fast/Flash/Fast/native-default/no-m5-tensor-v1` identity) into v1
    `trainer_state.json["preference_objective"]` and `checkpoint_id`, and rejects explicit
    `--cache-ref-logprobs` destinations overlapping training inputs, `<out>`, or reserved
    checkpoint artifact paths (including ASCII case variants).
    [cDPO & VfDPO contract](docs/FP_CONTRACT_RL.md) ·
    [LoRA resume contract](docs/FP_CONTRACT_LORA_RESUME.md) ·
    [CLI reference](docs/CLI_REFERENCE.md#22-rustymetal-lora-train--rustymetal-dpo-train-cli-flags)
- Pure-Rust `C0` EXL3 & EXL2 reference decoders and exact software binary16 arithmetic
  (`crates/reference/src/ops/half.rs`,
  `crates/reference/src/transcode/{exl3{,/codebook,/fwht,/trellis},exl2{,/layout}}.rs`,
  `crates/reference/tests/fixtures/transcode/{exl3,exl2}/`):
  - Adds exact signed `i128` dyadic software IEEE-754 binary16 arithmetic (`reference::ops::half`:
    `f16_add_rn`, `f16_sub_rn`, `f16_mul_rn`, `f16_fma_rn`, `i16_to_f16_exact`) with single-round
    RNE, gradual underflow, exact signed-zero rules, and canonical `0x7e00` NaN (zero `f32`
    double-rounding).
  - Adds `reference::transcode::exl3` (`Exl3Decoder`: `ThreeInst`/`Mcg`/`Mul1` `OnceLock` LUTs,
    circular ring unpack for integer `1..=8` and `Mul1`-only fractional `1.5`/`2.5`/`3.5` rates,
    `128 × 128` scalar FWHT pinned to `exllamav3` `reconstruct_had_tile` scalar fallback, zero-copy
    borrowed `AxisScaleView` `.suh`/`.svh` and legacy `.su`/`.sv` scale carriers) and
    `reference::transcode::exl2` (`Exl2Decoder`: `RawSerialized` pre-shuffle strip decoder with
    3-point binary16 scaling, `EXL2_MAX_GROUP_DECODED_ROWS = 65_504`, `32`-column exporter padding
    trim, and bijective `q_invperm` un-permutation), verified at `0-ULP` against checked-in
    dual-oracle harnesses (ARMv8.2-A `FEAT_FP16` C + Python exact `fractions.Fraction`).
    [EXL3 contract](docs/FP_CONTRACT_EXL3.md) ·
    [EXL2 contract](docs/fp-contract/quant.md#exl2-pre-shuffle-serialized-reconstruction-referencetranscodeexl2) ·
    [FP contract](docs/FP_CONTRACT.md)
- NB-LoRA `0-ULP` row-outer CPU startup & chunked SHA-256 (`crates/reference/src/procrustes/householder.rs`,
  `crates/reference/src/abliterate/subspace.rs`, `crates/rustymetal/src/lora/null_basis/basis.rs`,
  `crates/rustymetal/src/sha256.rs`):
  - Inverts strided column-major CPU loops in `apply_householder`, `check_complement`, and
    `basis_ortho_err_f64` to contiguous row-outer traversal with wave-bounded within-layer
    `std::thread::scope` parallelism and `[u8; 4096]` chunked `Sha256::update_f32_le_slice`,
    preserving exact ascending non-FMA reduction order (`0-ULP` bit-identical) and 1-layer
    `host_peak_bytes` bounds.
- Exact Riemannion optimizer (`--optimizer adamw|riemannion`) for dense 2D F32 LoRA across
  `rustymetal lora-train` and `rustymetal dpo-train`
  (`crates/rustymetal/src/optim/{mod,adamw,riemannion,riemannion_ops,trainer}.rs`,
  `crates/rustymetal/src/lora/{riemannion_elig,train,io,config/module,telemetry/mod}.rs`,
  `crates/rustymetal/src/lora/checkpoint/{riemannion_schema,schema/codec,identity,load,mod,fs,optim_io,nb_state}.rs`,
  `crates/rustymetal/src/lora/merge/{memory_estimate,riemannion_memory,inspect}.rs`,
  `crates/rustymetal/src/lora/train_probe/{optimizer_cli,cli,detached,mod,profile,profile_key,selection}.rs`,
  `crates/rustymetal/src/dpo/{checkpoint,trainer/{mod,update,ema}}.rs`,
  `crates/rustymetal/src/gguf/{open_plan,minicpm5}.rs`,
  `crates/rustymetal/examples/{lora_train,dpo_train}.rs`,
  `crates/rustymetal/examples/{lora_train_support,dpo_train_support}/*`):
  - Splits `src/optim.rs` into `src/optim/` (`OptimizerKind`, `TrainerOptimizer`, `Riemannion`,
    `RiemannionConfig`, math version 1) implementing Exact F32 two-pass unpivoted MGS QR,
    ordered triangular solves, optional global tangent clipping, single transported tangent state
    (`beta = 0x3f666666`), 5-step Newton–Schulz orthogonalization, single-decay retraction with
    raw-bit carry on zero step/direction, and atomic candidate validation/rollback (`0-ULP` CPU ==
    GPU and fork-resume across SFT and DPO).
  - Adds pre-mapping eligibility & PEFT geometry checks (`riemannion_elig.rs`, `optimizer_cli.rs`,
    `GgufHeaderPlan::read_resident_training`, MiniCPM5 folded query-gate parity, telemetry and
    SFT preference-resume refusal precedence), refusing IA³, DoRA, packed experts, `modules_to_save`,
    `--null-basis`, non-unit `--loraplus-lr-ratio`, `--max-lora-frob`, and non-resident/looped bases.
  - Binds `optimizer_kind = "riemannion"` + `adamw: null` + `"riemannion"` object into the v1
    `checkpoint_id` (preserving legacy AdamW framing, strict `TrainerState::from_json` tag checks,
    and single-buffer `m.<canon_name>` `optimizer_state.safetensors` with 6th metadata key), and
    adds `RiemannionMemory` (`8*n` logical persistent + staged QR/NS workspace + allocator page
    tails) to Phase B (`estimate_memory_for_schedule_with_optimizer`), detached `--preflight-only`
    (`run_detached_riemannion_preflight`), and Mode-A auto-probe (`nonresident_update_reserve` on
    fresh calibration and cache hits, keyed via `TrainProfileKeyInputs::riemannion`).
    [Riemannion contract](docs/FP_CONTRACT_RIEMANNION.md) ·
    [LoRA resume contract](docs/FP_CONTRACT_LORA_RESUME.md#riemannion-optimizer-state) ·
    [Mutation testing](docs/MUTATION.md#exact-riemannion) ·
    [CLI reference](docs/CLI_REFERENCE.md#22-rustymetal-lora-train--rustymetal-dpo-train-cli-flags) ·
    [Training guide](docs/lora.md)
- NB-LoRA residual-input null-basis reparameterization, exact `nb_lora_state.safetensors` resume,
  pre-mapping admission & export guards, and op-level SAC integration
  (`crates/reference/src/procrustes{,/householder}.rs`,
  `crates/rustymetal/src/lora/null_basis{,/basis,/headers,/targets}.rs`,
  `crates/rustymetal/src/lora/checkpoint/{nb_state,schema,schema/codec,identity,load,mod}.rs`,
  `crates/rustymetal/src/lora/{adapter,adapter/layer,adapter/install,merge,merge/patch,train_probe/detached}.rs`,
  `crates/rustymetal/src/steer/bank/snapshot.rs`,
  `crates/rustymetal/src/finetune/export{,/patched,/patched/staging}.rs`,
  `crates/rustymetal/examples/lora_train_support/{nb_args,nb_startup,nb_outputs,args,mod,ckpt,probe_runner}.rs`):
  - Adds `lora-train --null-basis BANK [--null-basis-id ID] [--null-basis-mode complement|direct]`
    constraining selected 2-D residual-input trunk projections (`q`/`k`/`v`/`gate`/`up`/shared/linear-attn
    inputs) to a frozen `F32` basis `N_s[D, k]` from an `rmx-subspace-bank-v1` `trunk_layers` bank
    (Pin-6 `f64` `reference::procrustes::householder_complement` in `complement` mode, or validated
    orthonormal columns in `direct` mode), folding `A_eff = A_nb @ N_s^T` identically across Exact
    forward, replay, PEFT export, and dense `merge_into` (`0-ULP` parity across CPU/GPU, interval
    `0`/`1`, `--sac`, and split resume).
  - Persists exact `F32` `A_nb` masters in `nb_lora_state.safetensors` plus `trainer_state.json["nb_lora"]`
    (`basis_sha256`, `state_sha256`, binding `nb_lora_basis_sha256` into v1 `checkpoint_id` after
    `ema` and `preference_objective` while keeping NB-LoRA mutually exclusive with both in Slice 1),
    refuses NB-LoRA checkpoints in `dpo-train --resume` (`DPO_NB_RESUME`), and integrates NB-LoRA
    one-layer fold scratch and `SavedTrainPlan::Sac` inheritance with `--sac`.
  - Validates headers, packed/fused projection geometry, target coverage, host/steady/install memory
    peaks (`detached_null_basis_need`), bank-to-output aliasing (`BankOutputs`), and in-place
    `--save-merged` directory collisions (`check_patched_export_dirs`, including symlink aliases)
    strictly before model mapping.
    [NB-LoRA resume & FP contract](docs/FP_CONTRACT_LORA_RESUME.md#nb-lora-null-basis-reparameterization) ·
    [CLI reference](docs/CLI_REFERENCE.md#nb-lora-residual-input-constraints) ·
    [LoRA merge contract](docs/FP_CONTRACT_LORA_MERGE.md)
- Op-level selective activation checkpointing (`--sac` / `LlamaModel::sac_enabled`,
  `SavedTrainPlan::Sac`) for `rustymetal lora-train` and `rustymetal dpo-train`
  (`crates/rustymetal/src/checkpoint/sac.rs`, `crates/rustymetal/src/grad/matmul_input.rs`,
  `crates/rustymetal/src/nn/training_checkpoint.rs`,
  `crates/rustymetal/src/lora/merge/{sac_memory,training_memory,inspect}.rs`,
  `crates/rustymetal/src/lora/train_probe/{cli,detached,headers,sac_roots,mod}.rs`,
  `crates/rustymetal/src/lora/checkpoint/{train_plan,load,mod}.rs`,
  `crates/rustymetal/src/dpo/{loss,trainer/mod}.rs`,
  `crates/rustymetal/src/extent/trainer.rs`,
  `crates/rustymetal/examples/{lora_train,dpo_train}.rs`,
  `crates/rustymetal/examples/{lora_train_support,dpo_train_support}/*`):
  - Captures native frozen base-projection outputs (`x_in`, `QKV`, `O`, `gate_up`, `down`) once in
    forward on admitted resident `ExecMode::Exact` dense Llama, Qwen2, and Qwen3 models and replays
    cheap layer ops via `sac_linear_base` primal-override custom VJPs over tensor-only
    `grad::matmul_input` helpers (`1×` base forward GEMM per traced side, `0-ULP` Exact parity with
    `dropout > 0` across dense/MLX-quantized/GGUF bases and LoRA/DoRA/IA³, full post-step allocator
    release).
  - Persists `SavedTrainPlan::Sac` (`ckpt_mode: "sac"`, `checkpoint_id` tag `2u8`, zero extra bytes
    when unset), preserves `sac_enabled` guard symmetry across `AttachedRefGuard`,
    `DetachedRefGuard`, `replay_snapshot`, `ExtentTrainGuard`, and `ProbeGuard`, routes DPO under
    SAC through sequential backward, and bills SAC saved-primal floor/excess + 1 replay workspace +
    256-row attention VJP scratch in loaded and detached `--preflight-only` Phase B (`SacLayerRootWidths`).
    [Grad checkpoint contract](docs/FP_CONTRACT_GRAD_CHECKPOINT.md#16-op-level-selective-activation-checkpointing---sac--llamamodelsac_enabled) ·
    [LoRA resume contract](docs/FP_CONTRACT_LORA_RESUME.md) ·
    [CLI reference](docs/CLI_REFERENCE.md#22-rustymetal-lora-train--rustymetal-dpo-train-cli-flags)
- Pure-Rust `C0 reference::transcode` quantisation bit-layout codecs, bounded-scratch CUDA
  un-shufflers, microscaling transcoders, and machine-checked fidelity proofs (`convert-s2`;
  `crates/reference/src/transcode.rs`,
  `crates/reference/src/transcode/{affine,affine/rows,cuda_pack,cuda_pack/marlin,microscale,microscale/inkling2,swizzle}.rs`):
  - Adds `#![deny(unsafe_code)]`, zero-dependency affine/centered fidelity certificates
    (`LosslessRepack` 0-ULP with independent metadata widen-back and centered destination offset
    checks; `ExactNibblesFp16Offset` `<= 2` monotonic F16 steps strictly for `Centered -> MlxFma`
    with `F16` scale+bias pair), non-involutive split-half-32/16 and adjacent-pair nibble swizzles,
    and `Q8_0 <-> MLX 8b <-> compressed-tensors` XOR-`0x80` codecs.
  - Adds strip-streamed `<= 1 MiB` CUDA un-shufflers for AutoAWQ `gemm`, GPTQ `V1`/`V2`, and Marlin
    `16 × 64` (`MARLIN_TILE_SCRATCH_BYTES = 3,072 B`), plus `NVFP4`/`MXFP4` microscaling codecs
    (with Pass-1 `O(1)`-scratch `E8M0 0xff` `InvalidScale` precedence before exponent-span
    `RequiresRequant`), MLX `nvfp4` folding, Inkling-2 `is_w13` remaps/2-D `MXFP8` scale expansion,
    and `FP8 E4M3` validation.
    [Quantisation transcode contract](docs/fp-contract/quant.md#quantisation-transcode-codecs-and-fidelity-proofs-referencetranscode) ·
    [FP contract](docs/FP_CONTRACT.md)
- M2 reverse GGUF-to-HF/MLX metadata, tokenizer, RoPE & MoE layout synthesis
  (`crates/rustymetal/src/gguf/hf_synth{,.rs,/{arch_cfg,atomic_io,planner,planner_helpers,tests,tests_guards}.rs}`,
  `crates/rustymetal/src/tokenizer/{gguf,hf_synth,hf_synth/tests,mod}.rs`):
  - Adds zero-`mmap`, zero-GPU, `#![deny(unsafe_code)]` M2 metadata synthesis
    (`synthesize_hf_config`, `synthesize_generation_config`, `synthesize_hf_quant_config`,
    `synthesize_hf_metadata`, `write_hf_metadata_dir`) covering `llama`/`mistral3`/`ministral3`
    (incl. Mixtral and Mistral SWA), `qwen2`/`qwen3`/`qwen2moe`/`qwen3moe`, `gemma4` (SWA/global,
    PLE, shared KV, double-wide MLP, parallel MoE), `nanbeige`, `lfm2`/`lfm2moe`, and
    `deepseek2`/`mistral4`/`kimi_k2`/`glm_moe_dsa`/`glm4_moe_lite` (refusing DSA-indexed
    `glm5next`) with mutually exclusive `TargetQuantMeta::{Dense, MlxAffine, MlxFp4, CudaHf, ModelOptNvfp4}`,
    `reference::rope::yarn_mscale` YaRN `attention_factor` synthesis, `MAX_SYNTH_LAYERS = 4096`
    pre-expansion bounds, and fail-closed refusals for Prism Hadamard, `rope_freqs.*` /
    `rope_factors_{long,short}.*`, active `attention.temperature_scale` (incl. implicit `0.1` on
    `mistral4` + YaRN unless `0.0`), non-DeepSeek2 partial RoPE / `value_length != key_length`, and
    unsupported `expert_gating_func` values.
  - Adds `0-ULP` whole-row interleaved-to-split-half RoPE un-permutation (`rope_unpermute_heads`,
    `unpermute_raw_rows_checked`, `Llama`/`Nanbeige` Q/K weights and biases) with lockstep `F32`
    NVFP4 `.scale` validation, bit-exact reordering, and per-expert slicing
    (`validate_nvfp4_scales`, `unpermute_f32_scale`, `unpermute_raw_rows_and_scale`,
    `slice_nvfp4_expert_scale`, disambiguating Gemma 4 model-owned `ffn_gate_inp.scale` /
    `ffn_down_exps.scale`), 1-D `ffn_gate_inp_shexp.weight` -> `[1, D]` reshape, and bounded
    `<= 64 MiB` (`MOE_EXPERT_SLAB_BUDGET_BYTES`, `MAX_MOE_SLAB_DESCRIPTORS = 65_536`)
    `plan_gguf_to_hf_tensors` / `plan_moe_expert_slabs` export planning for
    `MoeExportLayout::{StackedSwitchMlp, SplitPerExpert}` plus legacy split-expert pre-validation.
  - Adds reverse HF tokenizer synthesis (`tokenizer::hf_synth::{synthesize_hf_tokenizer_from_header, write_hf_tokenizer_files}`)
    for admitted GGUF `gpt2` pre-tokenizer families and `gemma4`, sharing `classify_gguf_specials`
    (factored out of `tokenizer/gguf.rs`) and `Tokenizer::gguf_bos` while refusing SPM, WordPiece,
    Unigram, duplicate token strings, and `lstrip`/`rstrip` models, backed by symlink-safe
    `write_atomic_batch_nofollow` publication with per-rename `FileId` checks and
    `hf_quant_config.json` / `chat_template.{jinja,json}` sidecar exclusivity.
    [Quantization synthesis contract](docs/fp-contract/quant.md#reverse-gguf-to-hfmlx-synthesis-ggufhf_synth-tokenizerhf_synth) ·
    [Quantiser notes](docs/QUANTIZE.md)
- Exact APO-Down (`--loss apo-down`), token-weighted preferences (`--loss token-weighted`),
  shifted-partition packed head scoring, and v1 `preference_objective` checkpoint binding for
  `rustymetal dpo-train`
  (`crates/rustymetal/src/dpo/{objective,weights,loss,checkpoint,trainer/{mod,ema,probe,sequential}}.rs`,
  `crates/rustymetal/src/lora/{batch,batch/{head_route,head_scores}}.rs`,
  `crates/rustymetal/src/lora/checkpoint/{preference_objective,identity,load,mod,schema}.rs`,
  `crates/rustymetal/src/lora/train_probe/{cli,headers,headers/head_vocab}.rs`,
  `crates/rustymetal/examples/{dpo_train,dpo_train_support/{objective_args,data,refs,mod,ckpt,probe_runner,train_loop}}.rs`):
  - Adds the 128-row chunked shifted-partition head scorer (`lora::target_log_probs`,
    `dpo::score_preference_side`, `PackedPreferenceScores`, `ScoreTail::Shifted`) returning packed
    FP32 `logp` and optional row `lse` with exact replay VJP and dense narrow-then-widen hidden
    cotangent parity.
  - Adds `PreferenceLossKind::ApoDown` (`DpoConfig::apo_down`, exact zero-offset
    `sigmoid(rw) - sigmoid(rw - rl)` over the existing v1 reference cache or `--no-ref-cache`
    live detached base, with attached-init step-0 `check_apo_down_step0` `<= 5e-3` zero-reward
    verification across every distinct scheduled index in update 0) and
    `PreferenceLossKind::TokenWeighted` (`DpoConfig::token_weighted`, `WeightedPreferencePair`,
    `PreferenceBatch::new_weighted`, `weights_sha256`, reference-free per-side weight-mass
    normalized margin objective with pre-mapping head-vocabulary validation via
    `inspect_hf_train_head_vocab` / `gguf_train_head_vocab`), plus pre-update non-finite operand
    refusals across both joint and sequential backward.
  - Binds optional `trainer_state.json["preference_objective"]` (`PreferenceObjective`,
    `PreferenceReferenceKind`, `DpoTrainer::{save_checkpoint_with_objective, from_checkpoint_with_objective}`)
    into the v1 `checkpoint_id` after `train_plan` and optional Tail-EMA (`ema`), preserves
    byte-identical legacy/EMA-only checkpoints, refuses `preference_objective` checkpoints in
    `lora-train --resume` (`ERR_LORA_PREFERENCE_RESUME`), and classifies combined EMA +
    `preference_objective` resume identity failures via `verify_cli_checkpoint_id` /
    `peek_trainer_state_for_resume` so orphaned or invalid EMA sidecars surface before objective
    mismatch errors.
    [DPO contract](docs/FP_CONTRACT_DPO.md#shifted-head-scores-and-selective-objectives) ·
    [LoRA resume contract](docs/FP_CONTRACT_LORA_RESUME.md) ·
    [CLI reference](docs/CLI_REFERENCE.md#22-rustymetal-lora-train--rustymetal-dpo-train-cli-flags) ·
    [Training guide](docs/lora.md)
- Streamed PLE/Engram `TableRingChannel`, 64-shard W-TinyLFU `ShardedRowCache`, `ScatterPrefetchPool`,
  unified `NgramIndexPlan`, and `reference::ngram` deterministic N-gram hash/prime generators
  (`crates/reference/src/ngram.rs`, `crates/rustymetal/src/ple_ring{,/host}.rs`,
  `crates/rustymetal/src/{ple,ple_overlay,array}.rs`,
  `crates/rustymetal/src/ple_store/{mod,wtinylfu,wtinylfu_shard,dedupe,layout,pread_file,prefetch,scatter_pool,scatter_workers,addressing,ngram_plan,overlay}.rs`,
  `crates/rustymetal/src/deepseek41/{mod,engram}.rs`,
  `crates/rustymetal/src/gguf/{ple_identity,deepseek41/engram,deepseek41/mod}.rs`):
  - Adds `C0 reference::ngram` (`#![forbid(unsafe_code)]`) for Qwen4 SplitMix64 multiplier derivation
    (`seed = 1234`, `16` primes `>= 10_000_000` → `160,003,086` active / `160,003,584` physical rows)
    and exact NumPy-compatible `SeedSequence` + `PCG64` (`XSL-RR-128/64`) + Lemire bounded sampling
    for DeepSeek-V4.1 (`10007 * layer_id`, `compressed_vocab = max_live(token_map) + 1`, consecutive
    primes `>= 16_000_000`), wiring explicit-first hash metadata with PCG64 generative fallback in
    `gguf/deepseek41/engram.rs` while keeping `deepseek41.engram.token_map` and `pad_token_id`
    strictly mandatory fail-closed.
  - Adds `M1 ple_ring` (`TableRingChannel`, `HostVecRingChannel`, `MetalUmaTableChannel` 2-slot
    `Unpooled` `StorageModeShared` ring gated by consuming `EvalTicket::wait()` retirement plus
    `Arc::get_mut` exclusivity, with `StagingTransportMode::CudaPinnedToGraphFixed` predeclared) and
    `PleStepTicket::finish_with_metal_consumer` via `ple_overlay.rs`.
  - Upgrades `M2 ple_store::StreamedPleStore` to 64-shard, 16-way W-TinyLFU `ShardedRowCache` (`0 B`
    heap on `budget == 0` or below `min_active_budget_bytes()`), zero-steady-state-allocation
    `DedupeArena` with `u32` epoch rollover, `ShardMap`/`TableLayout` (`8 KiB`
    `build_coalesced_4k_reads` + multi-page wide-row fragments), 2-slot `HostVecRingChannel`-pipelined
    `ScatterPrefetchPool` over `metal::sys::scatter::ScatterReadBackend` (leaf symlink resolution
    before `O_NOFOLLOW`, Darwin 3-mode cache policy, and deferred post-publish `StagedCacheCommit`),
    unified atomic `plan_step`/`commit_step` `NgramIndexPlan` (`Qwen4PlePlan`, `DeepSeekEngramPlan`),
    and moves `PleIdentity` JSON codec to `gguf/ple_identity.rs`.
    [SSD offload contract](docs/FP_CONTRACT_SSD_OFFLOAD.md) ·
    [DeepSeek V4.1 contract](docs/FP_CONTRACT_DEEPSEEK41.md#hyper-connections-and-engram) ·
    [Qwen4 contract](docs/FP_CONTRACT_QWEN4.md#4-n-gram-hashed-per-layer-embeddings-ple) ·
    [Mapped weights](docs/MAPPED_WEIGHTS.md#streaming-the-ple--engram-tables-from-nvme---offload)
- Zero-GPU streaming safetensors primitives (`DiskSafeTensors`, `ShardedSafetensorsWriter`),
  zero-allocation `reference::gguf_quant::quantize_row_into` + `warm_tables`, and unified
  `<= 64 MiB` conversion/quantization slab cap
  (`crates/rustymetal/src/safetensors/{disk,sharded,writer,publish}.rs`,
  `crates/rustymetal/src/gguf/split.rs`, `crates/rustymetal/src/gguf_write.rs`,
  `crates/rustymetal/src/gguf_quantize.rs`, `crates/rustymetal/src/gguf_quantize/{nvfp4,source}.rs`,
  `crates/rustymetal/src/hf_to_gguf/{stream,tensors,glm_loop/io,nemochonk/io}.rs`,
  `crates/reference/src/gguf_quant.rs`, `crates/reference/src/gguf_quant/*.rs`):
  - Adds M2 zero-`mmap`, zero-GPU `DiskSafeTensors` (`open_read_nonblock`, header-only parse,
    positioned `read_exact_at` slices/slabs safe on unpadded MLX shards) and crash-safe
    `ShardedSafetensorsWriter` (`ShardedWriteOptions`, `ShardedWriteReport`, `RawTensorSpec`,
    greedy `1..=99_999` sharding with `max_shard_bytes` in `[1 MiB, 64 GiB]` default `5 GiB`,
    8-byte space-padded headers, `4 MiB` `BufWriter`, `O(1)` open FDs, `FileId` + canonical-path
    input-collision and symlink/unsafe-path refusals, and journaled non-clobbering rollback
    committing `model.safetensors.index.json` last for `N >= 2` or `model.safetensors` for `N == 1`).
  - Adds `reference::gguf_quant::warm_tables` (eagerly initializing static `OnceLock` IQ1/IQ2/IQ3
    lookup tables before slab staging) and `reference::gguf_quant::quantize_row_into` (writing
    encoded GGUF rows directly into pre-allocated slices with zero per-call heap allocations while
    preserving whole-row `sigma2` for weighted `Q4_0`, `Q4_1`, `Q5_0`, and `Q5_1`).
  - Unifies the `SLAB_BUDGET_BYTES = 64 MiB` streaming slab cap (`gguf_write::slab_rows_for_budget`,
    refusing tensors whose minimum streaming unit exceeds `64 MiB`) and eliminates `mmap` across
    2-D and 3-D `DiskGguf` (`open_split_files_unmapped`), standard `hf_to_gguf` (including
    head-aligned Llama Q/K permutation, `SsmOut`, `ExpertStack2D`, `ExpertSlice3D`, and `KvB`),
    `glm_loop`, and `nemochonk` conversion/quantization paths, verified by cold-start zero-GPU,
    `TestAllocator` heap-peak, and `0-ULP` byte-oracle parity tests
    (`tests/quantize_suite/{slab_cap,slab_cap_parity}.rs`).
    [Quantization contract](docs/FP_CONTRACT_GGUF_QUANT_EXT.md) ·
    [GGUF quantiser](docs/fp-contract/gguf-quantiser.md) ·
    [Safetensors input](docs/QUANTIZE_SAFETENSORS.md) ·
    [Mapped weights](docs/MAPPED_WEIGHTS.md)
- Cross-OS zero-dependency host scatter I/O substrate (`metal::sys::scatter`), `O_DIRECT`-safe
  window alignment (`transport::outward_align_direct_window`), live `io_uring_available()` probe,
  Darwin `F_RDAHEAD` toggle, and `serve` macOS `RLIMIT_NOFILE` raise
  (`crates/metal/src/host_scatter/{mod,darwin_nocache,linux_abi,linux_uring,windows_iocp,pread_pool,slab_lease}.rs`,
  `crates/metal/src/{file_lock,file_nocache,posix_consts,sys,sys_linux,sys_windows,win32_abi}.rs`,
  `crates/rustymetal/src/transport.rs`, `crates/rustymetal/examples/serve/{cli,main}.rs`):
  - Adds `ScatterReadBackend` / `ScatterBackendKind`, `AlignedDiskRead`, `DirectReadWindow`,
    `validate_aligned_reads`, `build_coalesced_4k_reads`, `AlignedBounceSlab`, `RegisteredSlab` /
    `RegisteredSlabHandle` / `SlabConsumerLease`, `WaveGate`, and `drain_or_leak_resources` across
    Linux (`IoUringScatter` `IORING_OP_READ_FIXED` / `IORING_OP_READ` / `LinuxPreadPool` with raw
    syscalls, `O_NOFOLLOW`/`O_DIRECT`, and slab quarantine), Windows (`WinIocpUnbuffered` /
    `WinIocpBuffered` with `FILE_FLAG_OVERLAPPED`, `GetQueuedCompletionStatusEx`, non-short-circuiting
    completion accounting, and bounded cleanup drains), and macOS (`open_darwin_scatter_backend`
    with `DarwinCachePolicy::{Disabled, Preferred, Required}`, `set_file_nocache` `F_NOCACHE=48` +
    opt-in `set_file_rdahead` `F_RDAHEAD=45`, `QOS_CLASS_USER_INITIATED` workers, and `preadv` span
    coalescing up to `32` IOVs).
  - Wires `TransportCapabilities::io_uring_available` live via `sys::scatter::io_uring_available()`,
    exposes `transport::outward_align_direct_window` for unclamped block-multiple `O_DIRECT` reads
    at non-4 KiB EOFs, and calls `metal::sys::raise_nofile_soft_limit(DARWIN_OPEN_MAX)` (`10_240`,
    clamped to `rlim_max` without lowering a higher limit) at `serve` startup on macOS.
    [Mapped weights & transport](docs/MAPPED_WEIGHTS.md#weight-transport-substrate-rustymetaltransport) ·
    [Developer setup](docs/developing.md#crates)
- In-RAM FP32 Tail-EMA with v1 checkpoint binding and `<dir>/ema/` PEFT export (`--ema-decay D`,
  `--ema-start-step N`) for `rustymetal lora-train` and `rustymetal dpo-train`
  (`crates/rustymetal/src/lora/{ema,ema_cli,train,io,ia3,merge,merge/inspect,merge/training_memory}.rs`,
  `crates/rustymetal/src/lora/checkpoint/{ema_schema,ema_io,ema_export,ema_provenance,fs,load,mod,periodic,schema}.rs`,
  `crates/rustymetal/src/lora/train_probe/{cli,detached,mod,profile_key}.rs`,
  `crates/rustymetal/src/dpo/{checkpoint,trainer/mod}.rs`,
  `crates/rustymetal/src/{gguf/open_plan,preflight,wsp/patch}.rs`,
  `crates/rustymetal/examples/{lora_train,dpo_train}.rs`,
  `crates/rustymetal/examples/{lora_train_support,dpo_train_support}/*`):
  - Adds detached owned `F32` shadow buffers (`EmaConfig`, `EmaState`, `ema_recurrence_exact_f32`,
    `LoraTrainer`/`DpoTrainer::{enable_ema, with_ema, ema}`) covering all post-clamp trainable
    masters (`LoraAdapter::params()`: LoRA A/B, DoRA `m`, IA³ `ia3_l`, `modules_to_save`) with
    `0-ULP` live training invariance, separately rounded RNE `reference::ops` updates (zero FMA,
    Exact DAZ/FTZ, `-0.0` preservation), pre-commit finiteness checks, and atomic failed-step
    rollback.
  - Persists optional 5th streaming sidecar `ema_state.safetensors` (`e.<canon_name>`, zero mmap,
    `O_NOFOLLOW | O_NONBLOCK`) and `trainer_state.json["ema"]` (bound via non-circular
    `ema_payload_sha256` into `checkpoint_id` while keeping EMA-off legacy checkpoints byte-identical),
    exports EMA shadow weights strictly as standard PEFT files under `<dir>/ema/` once
    `completed_steps >= start_step` (omitted when `updates == 0`, verifying prior provenance on
    in-place overwrite/retirement, preserving unowned `<dir>/ema/` directories, and keeping
    `--save-merged` live-only with bidirectional path-overlap refusal), and auto-implies
    `--save-trainer-state`.
  - Adds `EmaMemoryFootprint` (`+4 * n` persistent shadow bytes + disjoint update/save scratch in
    Phase B via `estimate_memory_for_schedule_with_ema`), zero-mmap header-only EMA `--preflight-only`
    (`detached_fresh_ema_need` / `HeaderArchHints`, including GGUF/Qwen4 and `--resume`), and
    `ema_footprint` separation in Mode-A `TrainProfileKeyInputs`.
    [LoRA resume contract](docs/FP_CONTRACT_LORA_RESUME.md) ·
    [Grad checkpoint contract](docs/FP_CONTRACT_GRAD_CHECKPOINT.md#15-mask-aware-phase-b-preflight--256-row-vjp-scratch-billing) ·
    [DPO contract](docs/FP_CONTRACT_DPO.md) ·
    [CLI reference](docs/CLI_REFERENCE.md#22-rustymetal-lora-train--rustymetal-dpo-train-cli-flags) ·
    [Training guide](docs/lora.md#resume-a-training-run)
- Opt-in forward-only Exact DPO shared-prefix policy scoring diagnostic (`#[doc(hidden)]`
  `DpoTrainer::step_batch_prefixflow_probe`, `DpoPrefixFlowMode`, `DpoPrefixFlowEvent`;
  `crates/rustymetal/src/dpo/trainer/{prefixflow,sequential,mod}.rs`,
  `crates/rustymetal/src/nn/prefixflow.rs`, `crates/rustymetal/src/checkpoint.rs`,
  `crates/rustymetal/src/dpo/loss.rs`, `crates/rustymetal/src/lora/batch.rs`):
  - Captures owned per-layer native `(K, V)` (`GenericKv::Capture`) and the final prompt hidden row
    for admitted singleton DPO pairs on eligible Exact dense `llama`/`qwen2`/`qwen3` models
    (`dropout == 0.0`, frozen `lm_head`, active sequential-backward schedule), validates chosen
    targets before embedding or capturing the prompt (preserving stock error precedence), scores
    chosen and rejected suffixes via `GenericKv::Append`, verifies `0-ULP` policy NLL bit equality
    against `expected_bits`, and drops/verifies release of all captured nodes and buffers
    (`PrefixLifetime`) before running the unchanged sequential side VJPs (leaving ordinary
    `DpoTrainer` calls untouched).
    [Grad checkpoint contract](docs/FP_CONTRACT_GRAD_CHECKPOINT.md#4-sequential-dpo-pair-backward) ·
    [DPO contract](docs/FP_CONTRACT_DPO.md)
- Stage 0 Exact LoRA backward GPU time attribution (`stage0_attribution` in
  `rmx-train-kernel-trace-v1` on selected `lora-train` Metal GPU steps;
  `crates/rustymetal/src/array/train_trace.rs`,
  `crates/rustymetal/src/eval/profile/train_attribution{,/window}.rs`,
  `crates/rustymetal/src/gemma4/train_trace.rs`, `crates/rustymetal/src/grad/cotangent_trace.rs`,
  `crates/rustymetal/src/grad_attention/trace.rs`, `crates/rustymetal/src/lora/batch/head_route.rs`,
  `crates/rustymetal/src/lora/telemetry/{attribution,trace}.rs`,
  `crates/rustymetal/examples/lora_train_support/train_loop.rs`):
  - Adds diagnostic-only thread-local producer provenance (`train_trace`) across Gemma 4 layers,
    checkpoint replay, attention / GQA / key-fold VJPs, head-loss replay / hidden-gradient /
    log-softmax cotangent joins, and AdamW updates without altering graph identity, fusion, or
    scheduling.
  - Acquires an exclusive `TrainAttributionWindow` via `KernelTraceGuard::enter_attributed` (saving
    and restoring prior profiler/trace flags and leaving them untouched on refusal), reconciles
    per-command-buffer GPU nanoseconds and dispatch counts against full-step evaluator counters
    (`|measured_ns - ledger_ns| <= measured_buffers`), scores `3A Exact` / `3A Fast` / `3B Fast`
    against the inclusive 20% step-share threshold, emits `stage0_attribution` in `StepKernelTrace`
    (`dpo-train` omits it), and prints `TrainAttributionReport::diagnostic()` to stderr on
    `incomplete` or `no_winner`.
    [LoRA resume contract](docs/FP_CONTRACT_LORA_RESUME.md) ·
    [CLI reference](docs/CLI_REFERENCE.md#22-rustymetal-lora-train--rustymetal-dpo-train-cli-flags) ·
    [Training guide](docs/lora.md#training-telemetry-and-kernel-tracing)
- Selective per-layer activation checkpointing (`LlamaModel::checkpoint_mask`, `--checkpoint-layers N`),
  mask-aware 256-row Phase B preflight, `SavedTrainPlan` v1 checkpoint identity, and swap-safe
  Mode-A startup training auto-probe (`--autotune`, `--recalibrate`, `--mem-budget`, `--no-autotune`
  / `--no-tune-profile`) for `rustymetal lora-train` and `rustymetal dpo-train`
  (`crates/rustymetal/src/nn/training_checkpoint.rs`, `crates/rustymetal/src/gemma4/checkpoint.rs`,
  `crates/rustymetal/src/checkpoint.rs`, `crates/rustymetal/src/dpo/{loss,checkpoint,trainer/mod,trainer/probe}.rs`,
  `crates/rustymetal/src/extent/trainer.rs`, `crates/rustymetal/src/lora/{probe,checkpoint/{load,mod,schema,train_plan},merge/{inspect,training_memory},telemetry/jsonl}.rs`,
  `crates/rustymetal/src/lora/train_probe/{budget,cli,headers,mod,profile,profile_key,selection}.rs`,
  `crates/rustymetal/src/offload/cli.rs`, `crates/rustymetal/examples/{lora_train,dpo_train}.rs`,
  `crates/rustymetal/examples/{lora_train_support,dpo_train_support}/{ckpt,mod,probe_runner,setup}.rs`):
  - Adds `LlamaModel::checkpoint_mask: Option<Vec<bool>>` and `TrainingCheckpointSchedule` for
    admitted Slice-1 proven-Exact stacks (HF/GGUF `llama`, `qwen2`, `qwen3` standard attention +
    dense FFN, and resident HF/GGUF Gemma 4 text with zero PLE and zero shared KV; `0-ULP` Exact
    parity across empty, singleton, partial, and full masks, GPU == CPU), using deterministic
    layer ordering `(is_swa /* Global first */, Reverse(head_dim), physical_idx)` via
    `--checkpoint-layers N` (`0..=L`; refused with `--checkpoint-every`, `--grad-checkpoint`, or
    `--preflight-only`, `exit 2`), freezing `lm_head` on DPO positive masks/`--autotune`, and
    clearing/restoring `checkpoint_mask` alongside `checkpoint_every` in `replay_snapshot`,
    `DetachedRefGuard`, `AttachedRefGuard`, and `ExtentTrainGuard`.
  - Adds mask-aware Phase B memory accounting (`TrainingMemorySpec`, `estimate_memory_for_schedule`,
    `DpoMemoryMode::{None, Joint, Sequential}`, O(1) `attn_vjp_scratch_bytes` over `ATTN_BWD_CHUNK_ROWS = 256`
    tiles from `grad_attention::key_range`) and detached pre-mapping `--preflight-only --resume`
    (`detached_resume_need` / `run_detached_resume_preflight`) using bounded `trainer_state.json`
    and bounded model headers (`MAX_TRAIN_HEADER_LAYERS = 4096`) with zero weight mapping or
    optimizer/ref-sidecar I/O.
  - Persists `SavedTrainPlan` v1 (`train_plan` with exact keys `checkpoint_every`, `ckpt_mask`,
    `ckpt_mode`, domain-separated into `checkpoint_id` while preserving byte-identical legacy
    `None` round-trips) across final, periodic, depth-guard, and yield (`exit 75`) saves, with
    pre-mapping CLI-vs-saved validation and atomic schedule installation on `--resume` (plus
    `MAX_JSON_BYTES`-bounded `load_dpo_ref_meta` and checked atomic `save_dpo_ref_meta_atomic`).
  - Adds swap-safe Mode-A Metal GPU startup calibration (`--autotune`, `--recalibrate`,
    `--mem-budget BYTES` `>= 1M` via `is_train_mem_budget_flag`, `--no-autotune` /
    `--no-tune-profile`; validates every `--batch` occurrence in `1..=4`): materializes lazy AdamW
    state before measuring `m_static`, calibrates monotone floor anchors in Phase B (pre-checked
    against Phase B `!= Refuse` and `<= 94%` projected peak), runs up to 3 full-width Phase C
    finalists (`1` warmup + `2` timed read-only synthetic `probe_fwd_bwd_step` runs under `94%`
    projected / `95%` live / `256 MiB` swap-growth ceilings, retaining completed trials to pick
    the highest-ranked still-safe winner under refreshed headroom), caches validated `TrainProfileV1`
    plans atomically (`0o700`/`0o600`/`O_NOFOLLOW`/`64 KiB` cap; DPO keys include
    `(chosen_width, rejected_width)`) in `$XDG_CACHE_HOME/rustymetal/profiles/train-<sha256>.json`
    with live headroom revalidation on hit, and emits flushed `auto_probe` JSONL telemetry records
    outside `pure_train_ms`.
    [Grad checkpoint contract](docs/FP_CONTRACT_GRAD_CHECKPOINT.md#14-selective-per-layer-activation-checkpointing-llamamodelcheckpoint_mask) ·
    [LoRA resume contract](docs/FP_CONTRACT_LORA_RESUME.md) ·
    [DPO contract](docs/FP_CONTRACT_DPO.md) ·
    [CLI reference](docs/CLI_REFERENCE.md#22-rustymetal-lora-train--rustymetal-dpo-train-cli-flags) ·
    [Training guide](docs/lora.md#training-memory-preflight)
- GGUF host-offloaded untied token embeddings (`--offload-embed` / router `offload_embed`, `mem_budget`)
  and pre-open bundled MTP fencing (`crates/rustymetal/src/gguf/{host_embed,open_plan,embedding,prefetch}.rs`,
  `crates/rustymetal/src/nn/layers/embedding.rs`, `crates/rustymetal/src/filemap{,/windows}.rs`,
  `crates/rustymetal/src/offload/{cli,plan}.rs`, `crates/rustymetal/src/moe_store/gguf_load.rs`,
  `crates/rustymetal/src/serve/{admission,config,loader/admission,profile/unified,router_serve}.rs`,
  `crates/rustymetal/examples/{generate,serve}/*`, `crates/rustymetal/src/bin/cli/{daemon,models}/*`):
  - Adds `GgufHeaderPlan` / `GgufPlacement` pre-open planning with cross-platform `FileStamp` shard
    revalidation before and after header parsing and before mapping weight windows, `OpenBarrier::host_table`
    (`BarrierKind::HostTable`) carving untied GGUF `token_embd.weight` out of Metal weight windows, and
    `OpenBarrier::skip` fencing disabled bundled MTP tensors (`mtp.*`, `nextn.*`, `blk.{L..B}.*`) out of
    Metal windows and `Gguf::prefetch_weights` (skipping padding-only carved ranges).
  - Adds bit-exact `HostEmbedTable` host gather (`Dense(F32|F16|BF16)` raw bit preservation, exact F16/BF16
    widening under `--f32-residual`, all 26 `GgufFormat` decoders including NVFP4 per-row/scalar `.scale`
    rounding, deterministic parallel workers for `>= 16` tokens) and `OffloadPlan::HostEmbedTable`
    auto-placement on GPU `OffloadMode::Auto` before MoE streaming.
  - Wires `--offload-embed` on `generate`, standalone `serve`, and `daemon` passthrough precheck; adds
    per-model/`defaults` `offload_embed` and `mem_budget` in `--models-config` with pre-bind router
    eligibility checks (`precheck_router_embed`), shared header-only GGUF placement and Auto KV /
    NemoChonk MTP-off retry binding in router admission, `--mtp-p-min` refusal with `--no-mtp`/`--mtp 0`,
    and fail-closed `Error::Unsupported` guards for host-offloaded embeddings in full fine-tuning, LoRA
    `merge_into`, `in_memory_model_sha256`, and `check_wsp_supported`.
    [SSD offload contract](docs/FP_CONTRACT_SSD_OFFLOAD.md#host-token-embedding-and-bundled-mtp) ·
    [Serve reference](docs/SERVE_REFERENCE.md#host-token-embeddings-and-bundled-mtp) ·
    [Router config](docs/SERVE_ROUTER.md#--models-config-json) ·
    [Mapped weights](docs/MAPPED_WEIGHTS.md)
- Checked Unicode 15.1.0 Engram token-map normalizer & `tokenizer.json` builder
  (`crates/reference/src/{engram_vocab,unicode_nfkc_tables}.rs`,
  `crates/rustymetal/src/tokenizer/engram_map{,/decoder}.rs`,
  `scripts/gen_engram_unicode_tables.py`, `THIRD_PARTY_NOTICES.md`):
  - Adds zero-`unsafe` `reference::engram_vocab` with generated Unicode 15.1.0 NFKD / `Mn` /
    unconditional-lowercase tables (`UNICODE_VERSION = "15.1.0"`, reproducible from CPython 3.13
    stdlib or SHA-256-verified official `UnicodeData.txt` via `--check`), `normalize_engram_text`
    (NFKC→NFD / NFKD, `Mn` removal, unconditional lowercase, ASCII `[ \t\r\n]+` collapse, `U+E000`
    lone-space sentinel, Unicode `White_Space` trim, sentinel restore), `canonical_engram_key`
    (`U+FFFD` raw-piece bypass and empty-normalization fallback), ascending raw-ID first-occurrence
    interning (`CompressedTokenMap`, `DEEPSEEK41_RAW_VOCAB_SIZE = 129_280`,
    `DEEPSEEK41_COMPRESSED_VOCAB_SIZE = 99_092`, `MAX_VOCAB = 1 << 24`), `validate_prebaked_token_map`,
    and pad-latch-checked `with_dead_token_ids` masking that preserves `compressed_vocab_size`.
  - Adds `rustymetal::tokenizer::engram_map` (`build_engram_token_map_from_json`,
    `build_engram_token_map_checked`, `build_engram_token_map_from_file`,
    `EngramTokenMapSpec::deepseek41`) parsing object and Unigram-array `model.vocab` plus
    `added_tokens` overlays/protection across `ByteLevel`, `ByteFallback` (strict 6-byte `<0xHH>`),
    `Fuse`, `Metaspace`, literal-`String` `Replace` (skipping search for patterns longer than the
    current piece while keeping the unchanged-stage budget charge), `Strip`, and nested `Sequence`
    decoders under default `64`-step / `64 KiB`-piece / `64 MiB`-cumulative-decode /
    `64 MiB`-retained-key budgets, preparing checked derivation/validation for the downstream
    DeepSeek-V4.1 Safetensors loader while keeping GGUF loaders on baked `deepseek41.engram.token_map`
    / `engram.vocab_map`.
    [DeepSeek V4.1 contract](docs/FP_CONTRACT_DEEPSEEK41.md#hyper-connections-and-engram) ·
    [SSD offload contract](docs/FP_CONTRACT_SSD_OFFLOAD.md#3-ple--multi-head-hashed-n-gram-engram-addressing-t0-host-exact) ·
    [Third-party notices](THIRD_PARTY_NOTICES.md#engram-unicode-tables-unicode-30)
- Windows (`x86_64-pc-windows-msvc`) OS/FS portability and hardened `nvcuda.dll` / NVRTC loader
  (CUDA Slice S2b; `crates/metal/src/{win32_abi,sys_windows,sys_windows_fs,host_windows,fs_ops}.rs`,
  `crates/metal/src/cuda/{dynlib,ffi,cache,compile,buffer,command,device,slot,mod}.rs`,
  `crates/metal/src/{lib,buffer,sys,sys_linux,host,host_linux,linux_stub}.rs`,
  `crates/policy/tests/policy.rs`, `crates/rustymetal/src/bin/cli/{config,curl,daemon,launch,launch_agents,mod,models,setup,status,bench_share/http,tune/profile_io}.rs`,
  `crates/rustymetal/src/{filemap,safetensors,transport,video/file,preflight/autotune/*,lora/{checkpoint/*,telemetry/*,io,yield_ctl},dpo/ref_cache/*,extent/*,finetune/export/*,gguf_quantize/source,gguf_write/replace,hf_to_gguf/*/io,ple_store/*,serve/{fuse_adapter,spill_arena,watcher},wsp/*}.rs`):
  - Lifts `crates/metal`'s target gate to accept `x86_64-pc-windows-msvc` alongside macOS and glibc
    Linux (`x86_64` / `aarch64`), adding zero-dep Win32 FFI (`extern "system"`, zero `c_long`/`c_ulong`,
    static `size_of`/`align_of`/`offset_of` assertions for 8 Win32 ABI structs in `win32_abi.rs`):
    split `unmap_anon` (`VirtualFree`) / `unmap_file` (`UnmapViewOfFile`), 4 KiB page vs. 64 KiB
    `MapViewOfFile` allocation granularity (`vm_alloc_granularity()`, clamping views to
    `file_len - offset`), `SetConsoleCtrlHandler`, `WSAPoll` `Poller`, `LockFileEx` `FileLock`,
    `GlobalMemoryStatusEx` / `K32GetProcessMemoryInfo` / verified `TerminateProcess`, hardened
    `CreateFileW` `open_nofollow` (`FILE_FLAG_OPEN_REPARSE_POINT` + `FILE_TYPE_DISK`),
    `GetFileInformationByHandle` `FileId`/`FileStamp`, independent `ReOpenFile` positional I/O
    (with `NtQueryObject` handle-rights guard), `GetFinalPathNameByHandleW(VOLUME_NAME_GUID)`
    `dir_ops`, `FlushFileBuffers` `sync_dir`, and `ERROR_USER_MAPPED_FILE` replace diagnostics.
  - Adds hardened Windows `DynLib` in `crates/metal/src/cuda/dynlib.rs` (with shared policy in
    `crates/metal/src/cuda/nvrtc.rs`): loads `nvcuda.dll` strictly with
    `LoadLibraryExW(..., LOAD_LIBRARY_SEARCH_SYSTEM32)` (`0x0800`, never CWD), lazily resolves
    `nvrtc64_130_0.dll` / `nvrtc64_120_0.dll` via strict absolute `RUSTYMETAL_NVRTC_LIB` (or
    `%CUDA_PATH%\bin`, `<exe_dir>\nvidia\cuda_nvrtc\bin`, and
    `<exe_dir>\..\Lib\site-packages\nvidia\cuda_nvrtc\bin` with non-reparse regular-file
    verification, `/` -> `\` normalization on non-verbatim paths, and `0x0900`, then `0x1000`,
    returning `Error::Unsupported` when absent or `Error::InvalidArgument` on an invalid override),
    and uses `extern "system"` for `cu*` / `extern "C"` for `nvrtc*` with zero `transmute`.
  - Exposes safe `crates/metal::sys::fs`, migrates all non-test `std::os::{unix,fd}` sites across
    `crates/rustymetal/src/**` (including `lora::telemetry`, `lora::checkpoint::periodic`,
    `wsp/cov.rs`, and `serve/spill_arena.rs`) while preserving `#![deny(unsafe_code)]`, and adds
    `no_unix_os_imports_in_rustymetal_src` in `crates/policy/tests/policy.rs`.
  - Fails closed on unresolved Windows CLI roots (`config`, `daemon`, `launch`, `tune` profiles, and
    `PtxCache`, using absolute `%LOCALAPPDATA%\rustymetal\...` and never falling back to CWD),
    anchors explicit Windows `launch --config-dir` targets in `manifest.json`, and resolves Windows
    system curl via `GetSystemDirectoryW` (`<System32>\curl.exe`, surfaced in `models pull --dry-run --json`).
    [Developer setup](docs/developing.md#linux-cpu-builds) · [CLI reference](docs/CLI_REFERENCE.md#93-rustymetal-config)
- Structured training JSONL telemetry (`--telemetry-jsonl`) and scoped streaming Metal kernel
  tracing (`--trace-kernels`, `--trace-kernels-steps`) for `rustymetal lora-train` and
  `rustymetal dpo-train` (`crates/rustymetal/src/lora/telemetry/{mod,jsonl,paths,trace}.rs`,
  `crates/rustymetal/src/alloc.rs`, `crates/rustymetal/src/alloc/diag.rs`,
  `crates/rustymetal/src/dpo.rs`, `crates/rustymetal/src/dpo/trainer/mod.rs`,
  `crates/rustymetal/src/gguf.rs`, `crates/rustymetal/src/gguf/split.rs`,
  `crates/rustymetal/src/nn/weights.rs`, `crates/rustymetal/src/lora/checkpoint/periodic.rs`,
  `crates/rustymetal/examples/{lora_train,dpo_train}.rs`,
  `crates/rustymetal/examples/lora_train_support/{ckpt,loop_guard,mod,train_loop}.rs`,
  `crates/rustymetal/examples/dpo_train_support/{ckpt,mod,train_loop}.rs`):
  - Adds lock-free per-step peak tracking (`alloc::{reset_step_peak, step_peak_bytes}`) plus
    `#[doc(hidden)]` `alloc::{kernel_profile_active, kernel_trace_active}`,
    `PreferenceBatch::{seq_width, supervised_tokens}`, `DpoMicroBatchMetrics`,
    `DpoAccumulationEvent`, and `DpoTrainer::{step_accum_with_observer,
    step_accum_indexed_with_observer}` across all four DPO execution paths with zero extra trainer
    `eval` calls (`0-ULP` training-math invariance; `--telemetry-jsonl` preserves dispatch and
    command-buffer counts while scoped `--trace-kernels` splits and waits on per-node/region Metal
    command buffers within existing `eval` calls).
  - Appends strict RFC 8259 `rmx-train-telemetry-v1` (`schema: 1`, `crate::json`-only) JSONL
    events (`run_start`, `micro_batch` with `null` per-micro-batch timings on fused `accum == 1`
    and DPO reward fields on `dpo-train`, `opt_step`, `checkpoint_write`, `run_end`) via
    `O_NOFOLLOW` + `fstat().is_file()` append, flushing on `run_start`, `opt_step`,
    `checkpoint_write`, and `run_end` (including before cooperative yield `exit 75`).
  - Streams `rmx-train-kernel-trace-v1` (`schema: 1`) per-step Metal `kernel_profile` + ordered
    `kernel_trace` JSON in `O(1 step)` RAM (`KernelTraceFile` with `create_new(true)`,
    `O_NOFOLLOW`, `sync_all()` on `finish()`, and immediate `(dev, ino)`-checked `Drop` cleanup)
    guarded by RAII `KernelTraceGuard` strictly around selected 1-based global optimizer updates
    (`N` or `N..=M`, `1 <= N <= M`; outside step-0 DPO parity checks, probes, disk I/O, telemetry
    writes, and post-step logging; draining on `finish()` and discarding partial traces on
    error/unwind `Drop`).
  - Hardens pre-load fail-closed `exit 2` CLI & path validation: accepts space and `=` forms while
    rejecting space-form values starting with `-`, refuses `--preflight-only` combinations,
    non-macOS / `--cpu` `--trace-kernels`, out-of-window `--trace-kernels-steps` (via bounded
    `trainer_state.json <= 16 MiB` peek on `--resume`), trailing directory separators (`/` or
    `/.`), symlink/non-regular targets, and overlaps against reserved inputs/outputs/yield
    sentinels using bounded loader-compatible discovery (`64 MiB` HF index / GGUF header, `4096`
    dir entries, `256` periodic checkpoint dirs, `1024` split GGUF siblings, plus shared
    `periodic_parent_root` fallback inputs), failing closed on any budget, GGUF header, or
    `read_dir` error whenever an existing destination cannot be proven disjoint. Unknown flags
    (including deferred `--verify-recompute-norms`) return `<command>: unknown flag <flag>`
    (`exit 2`).
    [CLI reference](docs/CLI_REFERENCE.md#22-rustymetal-lora-train--rustymetal-dpo-train-cli-flags) ·
    [Training guide](docs/lora.md#training-telemetry-and-kernel-tracing) ·
    [LoRA resume contract](docs/FP_CONTRACT_LORA_RESUME.md) ·
    [DPO contract](docs/FP_CONTRACT_DPO.md)
- End-to-end `rustymetal serve`, router, and `daemon` wiring for `LoopGuard` and `<think>` effort
  elasticity (`crates/rustymetal/examples/serve/{args,cli,main,tokens}.rs`,
  `crates/rustymetal/src/bin/cli/daemon.rs`, `crates/rustymetal/src/bin/cli/daemon/loop_guard.rs`,
  `crates/rustymetal/src/serve/{loop_guard,loop_guard/request,loop_guard/history,loop_guard/tool_dedup,config,config/json_io,radix,radix/sampling,radix/mtp_step,batch_sample,batch_step,paged/step,paged/batch,spec_sidecar,openai,anthropic,ollama,ollama/request,responses,responses/prepare,http,metrics,stream,stream/text}.rs`):
  - Adds `--loop-guard`, `--loop-guard-close-ratio RATIO` (default `0.85`, `[0.50, 0.95]`),
    `--effort-elasticity`, and `--effort-default LEVEL` (`none|off|minimal|low|medium|high|max`)
    to standalone `serve`, repeated `-m` router mode, `--models-config` JSON (`loop_guard`,
    `loop_guard_close_ratio`, `effort_elasticity`, `effort_default` under `defaults` or `models[]`),
    and pre-spawn / pre-stop `daemon` passthrough validation, refusing `--embeddings` and
    bidirectional encoders pre-load (`exit 2`).
  - Resolves per-request Anthropic `thinking.budget_tokens`, explicit off switches, and effort
    precedence across OpenAI, Anthropic, Responses (including `/v1/responses/input_tokens`), and
    Ollama generation endpoints; forces protocol closes and bit-preserving `-inf` opener
    suppression across contiguous, `--paged-kv`, GPU batch presampling, grammar-masked, and
    speculative (MTP / sidecar / draft-model / n-gram) decode while discarding post-trigger
    verified draft tails; drops duplicate same-turn and unchanged-output cross-turn tool calls
    before streaming; and exposes `X-RustyMetal-LoopGuard` (via `Access-Control-Expose-Headers`)
    and Prometheus `rustymetal_loop_guard_triggers_total{reason="..."}`.
  - Pins `--models-config` mixed-flag CLI refusals to exit code `2` with literal-quoted field hints.
    [Serving reference](docs/SERVE_REFERENCE.md#reasoning-and-tool-loop-guard) ·
    [Router config](docs/SERVE_ROUTER.md#--models-config-json) ·
    [Loop-guard contract](docs/FP_CONTRACT_GRAMMAR_MASK.md#serving-loop-guard)
- Crash-safe in-process periodic checkpointing (`--save-every N`, `--keep-last-checkpoints K`) for
  `rustymetal lora-train` and `rustymetal dpo-train`
  (`crates/rustymetal/src/lora/checkpoint/{periodic,fs,mod,schema}.rs`,
  `crates/rustymetal/src/dpo/checkpoint.rs`,
  `crates/rustymetal/examples/{lora_train,dpo_train}.rs`,
  `crates/rustymetal/examples/lora_train_support/{ckpt,loop_guard,mod}.rs`,
  `crates/rustymetal/examples/dpo_train_support/mod.rs`):
  - Stages versioned snapshots inside `<out>/checkpoints/.tmp-step-DDDDDD-{pid}-{seq}/`, verifies
    required files and `(dev, ino)` ownership, atomically renames into
    `<out>/checkpoints/step-DDDDDD/` (backing up same-step replacements through `.old-step-*` with
    `same_file` verification and parent `sync_all()`), atomically writes
    `<out>/checkpoints/latest.json` (`LatestCheckpoint`, `format = "rustymetal.lora-checkpoint-latest"`,
    `version = 1`), and only then prunes canonical `step-DDDDDD` directories beyond `K` while
    protecting `protected_step` and removing lowest step numbers first.
  - Adds pre-load `exit 2` CLI and read-only destination validation
    (`PeriodicCheckpointConfig::{validate_cli, validate_destination_preload}` with lexical
    trailing-`/` and `/.` normalization), auto-implies `--save-trainer-state`, avoids double-saves
    with cooperative yield (`exit 75`) and `LoopDepthGuard`, and records `optimizer_kind = "adamw"`
    and optional `save_reason` (`SaveReason`, excluded from `checkpoint_id`) in `trainer_state.json`.
  - Stages snapshot-local `loop_depth_ref.json` (`ref_nlls` + exact `f32::to_bits()` `ref_nlls_bits`)
    in guarded `lora-train` periodic snapshots (preferring `<resume>/loop_depth_ref.json` first and
    failing closed `exit 2` when no baseline is found at `step > 0`), and persists `dpo_ref_meta.json`
    plus any validated `AttachedInitAdapter` ref cache loaded from outside `<out>` into `<out>` when
    absent there on `dpo-train` so multi-hop periodic forks (`A -> B -> C`) stay `0-ULP` self-contained
    without recomputing reference forwards (existing entries at `<out>`'s auto-cache path are not overwritten).
    [LoRA resume contract](docs/FP_CONTRACT_LORA_RESUME.md) ·
    [DPO contract](docs/FP_CONTRACT_DPO.md#4-reference-nll-cache---cache-ref-logprobs) ·
    [CLI reference](docs/CLI_REFERENCE.md#22-rustymetal-lora-train--rustymetal-dpo-train-cli-flags)
- Fast mixed-adapter LoRA decode bank with Metal step controls (`crates/kernels/src/step_control.rs`,
  `crates/kernels/src/msl/fast/{step_control.h,lora_moe_t1.metal}`, `crates/kernels/src/domains.rs`,
  `crates/kernels/src/bin/spillcheck/{inventory,reflection}.rs`,
  `crates/rustymetal/src/eval/lora_moe.rs`, `crates/rustymetal/src/lora/{bank,active,ffn}.rs`,
  `crates/rustymetal/src/{nn,gemma4}/{batch_decode,paged_forward}.rs`,
  `crates/rustymetal/src/serve/{lora_set,lora_set/decode,batch_step,paged/batch,engine/admit}.rs`):
  - Adds the 64-byte aligned `StepControlBlock` (`1152 B`, magic `0x52585343`) / `SlotControl`
    (`64 B`) wire ABI (`1..=16` active slots, up to `16` bank heads, up to `4` ordered routes per
    slot), `Domain::LoraMoe` (`CompileOptions::bit_exact()` over `msl/prelude.metal` +
    `msl/dtype.metal`, 4 zero-spill `t1_lora_moe_{shrink,expand_add}_{f32,bf16}` pipelines audited
    by `spillcheck`), and `Prim::LoraMoeBankAdd` (0-ULP GPU == CPU twin, raw-bit bypass
    preservation, refused by autodiff).
  - Packs eligible dense additive LoRA heads into `LoraMoeBank` (`Dtype::BF16` only when every
    eligible head has native `BF16` `A` and `B` weights, otherwise `Dtype::F32`; refuses DoRA/IA³/
    `modules_to_save`, packed 3-D experts, rank `0`, non-finite scales, `u32` offset/extent
    overflow, and BF16 packing overflow) and executes eligible Fast GPU mixed-adapter single-token
    decode batches (`2..=16` slots, generic GQA `Standard` and non-PLE/non-KV-sharing `Gemma4`,
    contiguous and `--paged-kv`) through one shared base forward.
  - Enforces the 16-head bank cap and 4-head-per-slot cap in `serve::lora_set`, adds optional
    `"modality"` (`"all"|"text"|"vision"|"audio"`) on per-request `"lora"` and
    `POST /lora-adapters` with turn-modality admission scoping into `AdapterSetKey` /
    `scope_hash()`, and partitions mixed batches whenever packing would change dense GGUF
    activation schedules (including re-checking surviving slots after `--paged-kv` overcommit
    isolation removes an active slot with HTTP 503).
    [LoRA bank contract](docs/fp-contract/lora.md#fast-mixed-adapter-decode-bank) ·
    [Serving reference](docs/SERVE_REFERENCE.md#lora-adapters--control-vectors)
- Zero-dependency CUDA Driver API + NVRTC HAL scaffold and PTX/CUBIN disk cache (`crates/metal/src/cuda/`,
  feature `cuda` forwarded across `crates/metal`, `crates/kernels`, `crates/rustymetal`, and `crates/capi`;
  `crates/metal/src/lib.rs`, `crates/rustymetal/src/eval.rs`):
  - Exposes `metal::cuda` unconditionally for cross-platform ABI/layout/cache compilation and tests; on
    glibc Linux (`x86_64` / `aarch64`) with `--features cuda`, replaces `linux_stub` by re-exporting the
    11 `metal` GPU handle types (`Device`, `CommandQueue`, `Buffer`, `Library`, `Function`,
    `ComputePipeline`, `BinaryArchive`, `PipelineArchive`, `CommandBuffer`, `ComputeEncoder`,
    `CompileOptions`) and pass-through `autorelease_pool`. (HAL/FFI scaffold only; CUDA compute kernels
    and NVIDIA hardware 0-ULP verification are not yet wired.)
  - Adds RAII `DynLib` (`dlopen`/`dlsym`/`dlclose`, zero `transmute`) loaders for `libcuda.so.1`
    (`cuInit(0)`, failing closed with `Error::NoDevice` when absent) and shared lazy NVRTC
    resolution (`crates/metal/src/cuda/nvrtc.rs`: strict absolute `RUSTYMETAL_NVRTC_LIB`,
    `<CUDA_PATH>/lib64`, `<exe>/../{lib,lib64}/python3.<minor>/site-packages/nvidia/cuda_nvrtc/lib`,
    then `libnvrtc.so.13` / `libnvrtc.so.12`, failing closed with `Error::Unsupported` when absent or
    `Error::InvalidArgument` on an invalid override).
  - Implements primary-context `Device` (`load_ptx`, `load_module_bytes` with `validate_module_image`
    bounds-checking ELF64 little-endian CUBINs, fatbin v2 `0xba55ed50`, rejecting pointer-bearing
    `__fatBinC_Wrapper_t` `0x466243b1`, requiring NUL-terminated PTX, and passing
    `CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES` by value), `Buffer` (`cuMemAlloc_v2`, `cuMemHostRegister_v2`
    no-copy with VRAM fallback, async H2D/D2H/D2D/memset DMA), `PinnedHostBuf` (`cuMemAllocHost_v2`),
    and `RegisteredHostMem` (raw-pointer `Pod` read/write only, draining in-flight DMA in `Drop`).
  - Implements ref-counted `CommandQueue` (`StreamInner`), `!Send`/`!Sync` `CommandBuffer` &
    `ComputeEncoder` with `RetainedResources` (`Arc<ModuleInner>` / `Arc<BufferBacking>` drained on drop
    or leaked via `core::mem::forget` if GPU completion cannot be confirmed), shared `CommandState`
    encoding-close & first-error latch, fixed `[SlotArg; 32]` `SlotTable` (`MAX_SLOTS = 32`,
    `MAX_INLINE_BYTES = 4096`, `InlineSlot`) validated against `cuFuncGetParamInfo` (CUDA 12.4+; refuses
    unchecked launches when absent), `CudaEvent`, `CudaGraph`, and `CudaGraphExec`. Stream graph capture
    entry (`CommandQueue::begin_capture` / `end_capture`) is disabled in Slice C2 (`Error::Unsupported`),
    and command-buffer/dispatch paths fail closed if a stream is capturing or invalidated.
  - Adds `NvrtcCompiler`, `NvrtcCompileOptions` (`bit_exact`: `--fmad=false --ftz=true --prec-div=true
    --prec-sqrt=true`; `fast_t1`: `--fmad=true --use_fast_math`), and content-addressed `PtxCache`
    (`RXCU` v1, 52-byte header with pure-Rust FIPS 180-4 SHA-256 checksum, `0o700` `O_NOFOLLOW` directory,
    atomic exclusive rename, `RUSTYMETAL_CUDA_CACHE_DIR` / `XDG_CACHE_HOME` / `$HOME/.cache` / UID-scoped
    temp-dir resolution, and self-healing on `Error::Format`).
  - Disables generated MSL kernel fusion in `rustymetal::eval` (`EvalOptions::default().fuse` and
    `run_submit`) on Linux and Windows builds with `--features cuda`.
    [Developer setup](docs/developing.md#linux-cpu-builds) ·
    [Fusion contract](docs/fp-contract/fusion-autodiff.md)
- M0 backend-agnostic weight transport substrate (`rustymetal::transport`, zero `unsafe`,
  registered in `M0` in `crates/policy/src/arch/mod.rs`; `crates/rustymetal/src/transport.rs`,
  `src/transport/backends.rs`, `src/alloc.rs`, `src/preflight.rs`, `crates/metal/src/{sys,sys_linux}.rs`):
  - Adds `WeightTransport`, `WeightShard` (`OsWeightShard` with non-blocking open and fd-based
    `fstatfs` `TMPFS_MAGIC`/`RAMFS_MAGIC` detection on Linux), `TransportCapabilities::probe`
    (including `rlimit_memlock_bytes`), `TransportPolicy`, `TransportTier`, `resolve_tier`,
    `create_transport`, `FutureTensor` (`FutureWeight`) and `TransferTicket` (both draining pending
    transfers synchronously on drop before freeing `Storage` or slab leases), and
    `CollectiveWeightBroadcaster` (`validate_world_topology` bounding local collectives to `1..=8`
    GPUs and refusing multi-node RDMA/Mooncake with `Error::Unsupported`).
  - Implements `UmaCoherentTransport` (`0 B` staging), `TmpfsDirectDmaTransport` (`0 B` staging,
    RAII registration accounting, and clean downgrade to `StagedPinnedRingTransport` on registration
    failure unless `TmpfsStrict`), and `StagedPinnedRingTransport` (`64–256 MiB` 3-slot pinned ring,
    default `192 MiB` or `96 MiB` when host RAM `< 32 GiB`, outward `4 KiB` alignment slicing, and
    `Condvar` slot backpressure).
  - Exposes `alloc::{host_staging_bytes, peak_host_staging_bytes, device_vram_live_bytes,
    device_vram_peak_bytes}`, public `alloc::Storage` (`byte_len`, `read_bytes`),
    `preflight::assess_with_staging`, and `preflight::check_vram_and_staging_budget`.
    [Mapped weights & transport](docs/MAPPED_WEIGHTS.md#weight-transport-substrate-rustymetaltransport)
- Pure host-side `rustymetal::serve::loop_guard` core and stream/parser hooks (library substrate;
  `crates/rustymetal/src/serve/loop_guard.rs`,
  `loop_guard/{cycle,tool_dedup}.rs`, `serve/stream.rs`, `serve/stream/text.rs`,
  `serve/tools/parser.rs`):
  - Adds `LoopGuardConfig`, `LoopGuardState`, `GuardPhase`, `LoopGuardTrigger` (`header_tag` /
    `LOOP_GUARD_HEADER = "X-RustyMetal-LoopGuard"`), `EffortLevel`, `thought_ceiling` (precedence:
    explicit `budget_tokens` > effort table > `floor(max_new * close_ratio)` reserve cap; dormant
    when `max_new < 32`; grammar-engaged safety suppression), and `resolve_protocol_tokens` across
    all 6 `ThoughtProtocol` variants (`XmlThink`, `BracketThink`, `GemmaChannel`, `MuseAtem`,
    `Harmony`, `Inkling2`).
  - Adds fixed-memory (`4 KiB`) SplitMix64 polynomial rolling suffix-hash `CycleDetector` (`512`
    tokens + `256` prefix hashes, periods `1..=64` with exact `u32` slice verification) and
    `ToolCallDedupTracker` (`canonical_tool_call_hash` with `rmx-tool-ast-v1\0`,
    `tool_output_hash` with `rmx-tool-out-v1\0`, bounded `HISTORY_HASH_CAP = 256` stateful-polling
    cross-turn dedup).
  - Adds `TokenStreamDecoder::is_in_thought_channel`, `ThinkSplitter::is_in_thought`, and
    `ToolStreamParser::pop_last_call` hooks.
- Vision projector residency policies, idle eviction, materialized header-based projector accounting,
  and vision residency telemetry in `rustymetal serve`
  (`crates/metal/src/lib.rs`, `crates/rustymetal/examples/serve/{args,cli,encoder,main}.rs`,
  `crates/rustymetal/src/serve/{anthropic,config,embed,encoder,media,metrics,ollama,openai,responses}.rs`,
  `crates/rustymetal/src/serve/{encoder/control,engine/admit,engine/tick,engine/tick/queue,media/residency,sampling/io}.rs`,
  `crates/rustymetal/src/vision/{lazy,media,media/residency,media_frames,weights}.rs`,
  `crates/rustymetal/src/vision.rs`, `crates/rustymetal/src/audio/{mod,whisper}.rs`,
  `crates/rustymetal/tests/multimodal/lazy_mmproj.rs`):
  - Adds standalone `--vision-residency lazy|lazy-unreserved|eager` (default `lazy`; `VisionResidency`)
    and `--vision-idle-ttl SECONDS` (default `0`, disabled; `eager` requires `0`) for causal and
    bidirectional-encoder servers with a vision `--mmproj`, validating explicit flags before host
    startup (`exit 2` in router mode, without a vision `--mmproj`, or on invalid combinations).
  - Counts each modality's materialized logical tensor bytes from unmapped GGUF headers in
    `vision::weights::HeaderWeights` (including widened dense `F32` tensors, quantized tensor byte
    sizes, and generated `F32` tensors), feeding standalone startup admission
    (`MediaStore::projector_reservation`) and `lazy-unreserved` live headroom checks
    (`vision_projector_bytes() + budget_bytes()`).
  - Adds `Error::ResourceExhausted`, refusing unreserved vision loads before opening projector files
    when live headroom is insufficient or unknown (HTTP `503` `vision_projector_oom` across OpenAI,
    Anthropic, Responses, Ollama `/api/chat` and `/api/generate`, causal `/v1/embeddings`, and
    bidirectional encoder `/v1/embeddings` + `/api/embed`), and delays SSE response headers for
    streaming image requests on `/v1/chat/completions`, `/v1/messages`, and `/v1/responses` until
    the first post-admission event.
  - Holds `VisionRequestLease` across queued/in-flight image requests (pruning cancelled queued image
    jobs even while slots are busy), wakes standalone causal and encoder workers every
    `min(ttl, 1s)` to evict idle projectors and unheld cached media rows via
    `MediaStore::evict_idle_encoders` (preserving the handle table for KV prefix reuse and calling
    `alloc::clear_cache()`), and exposes `is_vision_loaded`, `vision_resident_bytes`, `vision_loads`,
    and `vision_evictions` in `GET /props` (causal, router, and standalone encoder) plus
    `rustymetal:vision_*` / `rustymetal:model_vision_*` series in `GET /metrics` (adding `GET /props`
    and `GET /metrics` to the standalone bidirectional encoder server).
    [Serving reference](docs/SERVE_REFERENCE.md#image-and-audio-input---mmproj) ·
    [Router](docs/SERVE_ROUTER.md#telemetry) ·
    [Vision notes](docs/VISION.md#54-prompt--prefix-cache-persistence-and-request-limits) ·
    [Audio/multimodal contract](docs/FP_CONTRACT_AUDIO_MULTIMODAL.md)

### Changed

- PyPI release workflow (`.github/workflows/pypi.yml`, `scripts/pypi_wheel_audit.py`) now gates
  `linux-cuda` and `windows-cuda` wheel builds off `refs/tags/v0.5.*` release tags so `v0.5.*`
  releases verify (`expected_platforms_for_tag`) and publish only the macOS Apple Silicon
  (`macosx_14_0_arm64`) CLI wheel while rejecting any unexpected wheel artifacts (`workflow_dispatch`
  and non-`v0.5.*` `v*` tags retain all three wheels). [Releasing](docs/RELEASING.md#pypi-binary-wheel-github-actions)
- Shared `MAX_INLINE_BYTES = 4096` constant and `assert_inline_bytes_len` helper in
  `crates/metal/src/limits.rs`, unifying the 4 KiB `ComputeEncoder::set_bytes` assertion across
  the Metal encoder (`command.rs`), CPU stub (`linux_stub.rs`), and CUDA encoder (`cuda/command.rs`)
  while preserving the `cuda::slot::MAX_INLINE_BYTES` re-export and its typed error.
- Verbatim GGUF `Q2_K` and `Q3_K` weight storage (`crates/reference/src/gguf.rs`,
  `crates/reference/src/gguf/{lowbit,pack,repack}.rs`, `crates/rustymetal/src/gguf_quant.rs`,
  `crates/kernels/src/msl/{gguf,gguf_qmv}.metal`,
  `crates/kernels/src/msl/fast/{gguf_lowbit_t1,gguf_policies_t1,moe_bucket_qmv_t1}.metal`):
  - Stores `Q2_K` verbatim as 21 LE `u32` words (84 bytes, 4-byte block stride) and `Q3_K` verbatim
    as 55 LE `u16` elements in the `Dtype::F16` raw bit-carrier (110 bytes, 2-byte block stride,
    removing the 2-byte repack padding from 112 B / 3.5 bpw to 3.4375 bpw), enabling zero-copy
    mapped weights and direct Class 1 SSD offload arena `pread`s while keeping `0-ULP` Exact parity
    (with raw-bit aligned copy fallback for `+2`-byte `Q3_K` row/expert splits and `f32`
    reconstruction before T1 `half4` staging).
  - Caps F16 `Q2_K` bucketed MoE gate/up QMV (`moe_bucket_qmv_t1.metal`) to `ROW_CHUNK = 2` rows
    per pass to eliminate lane register spills on M3 Ultra.
  - Tests: `crates/rustymetal/tests/quant_layouts/q2k_q3k_layout.rs`,
    `crates/rustymetal/tests/fast_t1_gguf/q2k_q3k_verbatim.rs`,
    `crates/rustymetal/src/gguf/tests.rs`, `crates/rustymetal/src/eval/quant_tests.rs`,
    `crates/rustymetal/tests/offload/{moe_store_slice2,moe_parity}.rs`.
    [Quant layout](docs/QUANT_LAYOUT.md) · [Mapped weights](docs/MAPPED_WEIGHTS.md) ·
    [Quant contract](docs/fp-contract/quant.md) · [MoE contract](docs/fp-contract/moe.md#fast-gguf-decode-for-q2_k) ·
    [SSD offload contract](docs/FP_CONTRACT_SSD_OFFLOAD.md#61-byte-identity--3-way-layout-classification-offloadweightformat)
- Dynamic OS VM page-size support across `crates/metal` (`ReadOnlyMap::map_file`,
  `ReadOnlyMap::page_size`, `HostMem::map_file_range`, `advise_willneed`, `release_readonly`),
  `filemap::FileImage`, and `preflight::{is_supported_vm_page_size, multiplier_for}`: accepts
  runtime `4 KiB`, `16 KiB`, and `64 KiB` VM page sizes on Linux while preserving the strict
  `16 KiB` (`PAGE_SIZE`) Metal no-copy contract and clean unmapped fallback on macOS.
  [Mapped weights](docs/MAPPED_WEIGHTS.md) · [Training preflight](docs/lora.md#training-memory-preflight)

### Fixed

- Detached GGUF SAC `--preflight-only` root-width parity (`crates/rustymetal/src/lora/train_probe/{headers,sac_roots}.rs`,
  `crates/rustymetal/tests/lora_resume/sac_split_gguf.rs`): `parse_gguf_train_topology` now reads
  the merged split GGUF tensor directory (`read_split_tensor_header`) for SAC disqualification
  checks and embedding activation dtype (`gguf_activation_dtype_bytes`), and
  `resolve_gguf_sac_root_widths` bills uniform `act_dt` across layers to match default GGUF loading
  (`gguf/model.rs:297,432`) instead of overbilling on-disk F32 projection dtypes across split shards.
  [Grad checkpoint contract](docs/FP_CONTRACT_GRAD_CHECKPOINT.md#16-op-level-selective-activation-checkpointing---sac--llamamodelsac_enabled)
- `rustymetal serve --paged-kv` now returns HTTP `503` (instead of `500`) when paged KV pool
  exhaustion surfaces from `BlockAllocator::alloc`, `PagedKvPool::begin_append`, or
  `PagedKvPool::begin_batch_append` (`crates/rustymetal/src/kvcache/{pool,pool/batch,pool_alloc}.rs`,
  `crates/rustymetal/src/serve/paged/{batch,step}.rs`): `fail_paged_slot_error` classifies typed
  `Error::Unsupported` payloads against shared `POOL_EXHAUSTED_PREFIX` (`"PagedKvPool exhausted"`)
  via `is_pool_exhausted_error` before `Error::Display` formatting (`"unsupported: ..."`), keeping
  other `Error::Unsupported` payloads and non-`Unsupported` variants on HTTP `500`.
  Tests: `serve::paged::step::tests::fail_paged_slot_error_classifies_pool_exhaustion`.
  [KV contract](docs/fp-contract/kvcache.md#paged-kv-pool)

## [0.5.4] - 2026-12-30

### Added

- `rustymetal tune --dry-run --json` emits structured JSON (`dry_run`, `arch`, `chip`, `os`, `sha`, `candidates`, `out`) instead of plain text (`crates/rustymetal/src/bin/cli/tune/mod.rs`).
- `rustymetal bench` and `doctor` map GGUF `general.file_type` codes `40` (`Q1_0`) and `41` (`Q2_0`) explicitly and fall back to `"unknown(<id>)"` for unmapped IDs rather than reading 1D `F32` norm tensors (`crates/rustymetal/src/bin/cli/doctor.rs`, `bench.rs`).
- `scripts/bench_matrix.py` uses a baseline-relative swap ceiling (`max(30 GB, start_swap + 16 GB)`) so static pre-existing cold swap on hosts with abundant free RAM does not false-kill runs.
- Verified v0.5.4 M3 Ultra 14-model benchmark matrix (`3a2544c4` vs `llama-bench b13368`: `6/14 >= 1.00x tg64`, `11/14 >= 0.90x`, `8/14 >= 1.00x pp4096`, `13/14 >= 0.90x`, zero regressions `> 2.7%` vs v0.5.3) published in `README.md` and `site/leaderboard/` feeds.
- Dense unquantised paged KV (`serve --paged-kv`, router key `paged_kv`) for Llama 4 GGUF
  (`general.architecture = "llama4"`, Scout & Maverick) across `ExecMode::Exact` (GPU and CPU) and
  `ExecMode::Fast` (Metal GPU) (`crates/rustymetal/src/llama4/paged_forward.rs`,
  `src/kvcache/pool/{geom_llama4,irope,batch,geom}.rs`, `src/serve/paged/estimate_llama4.rs`,
  `src/serve/{admission,loader/admission,paged,router,router_serve}.rs`,
  `src/moe_store/{gguf_load,gguf_scan,layout,partition}.rs`, `src/gguf/model.rs`,
  `examples/serve/{args,cli,main,paged_startup}.rs`):
  - Pools global NoPE layers (`N_glo = L / no_rope_layer_step`) under the chunked `C > 0` schedule
    or all `L` layers (with RoPE and configured post-RoPE Q/K RMSNorm intact) when `C == 0`
    in `PagedKvPool`, while keeping 3:1 chunked local iRoPE layers (`C > 0`, `KvSpanKind::ChunkedIrope`)
    in per-slot open partial chunks (`PagedSeq::irope`, `<= C` rows, dropping to `0 B` at `len == 0`
    and every `len % C == 0` chunk seam) with zero new Metal kernels: pooled layers reuse dense paged
    kernels (`KvAttentionPaged`, `FlashAttentionPaged` when `C == 0`, `FastKvAttentionPaged`) plus
    lazy multi-token Exact gather (`write_and_attend_layer_exact_gather` + per-layer
    `commit_with_block_roots` staging) for `0-ULP` (`to_bits()`) GPU == CPU == contiguous parity;
    chunked iRoPE layers reuse `AttnImpl::Exact`, `try_fast_flash_attention`, and Fast GPU
    `try_fast_flash_decode_batch` (`ring = 0`) with per-slot NoPE temperature elision, chunk-seam
    radix forks (`n % C == 0`), open-chunk rewind checks, and in-place GPU `WriteSlice` donation with
    immutable rollback on `eval()` failure.
  - Resolves `--kv-quant auto` to dense (`None`) and `--attn auto` to `exact` for chunked `C > 0`
    iRoPE (`flash` in Fast when `C == 0`), refusing explicit non-dense `--kv-quant`,
    `--kv-sparse-top-k`, chunked `C > 0` `--attn flash`, dynamic RoPE, zero-global-NoPE schedules,
    malformed headers, and budget overflows header-only pre-load (exit `2` on GGUF).
  - Connects planned pre-load standalone (`precheck_llama4_paged`) and router
    (`estimate_model_bytes_for_router_budget`) admission with the GGUF MoE offload planner via shared
    metadata descriptors (`MoeLayerMetaDesc`, `plan_gguf_moe_offload_meta`,
    `Gguf::load_model_with_offload_and_kv_reserve`), passing the same KV reservation and effective
    working-set cap override to GGUF offload planning.
    [Llama 4 contract](docs/FP_CONTRACT_LLAMA4.md#14-paged-kv-serve---paged-kv-forward_batch_tokens_paged) ·
    [KV contract](docs/fp-contract/kvcache.md#paged-kv-pool) ·
    [SSD offload contract](docs/FP_CONTRACT_SSD_OFFLOAD.md#63-operation-order-side-tensor-orig_idx-chunking--prefill-double-buffering) ·
    [Serving reference](docs/SERVE_REFERENCE.md#overview--flags)

- Dense unquantised paged KV (`serve --paged-kv`, router key `paged_kv`) for text-only
  Muse-Glimmer (`general.architecture = "muse-glimmer"`, requiring `>= 1` global NoPE layer and
  non-dynamic RoPE) across both `ExecMode::Exact` (GPU and CPU) and `ExecMode::Fast` (Metal GPU)
  with `AttnImpl::Exact` and `AttnImpl::Flash` (`D <= 512`;
  `crates/rustymetal/src/muse/paged_forward.rs`, `src/serve/paged/muse.rs`,
  `src/kvcache/pool/{geom,attend,batch,swa}.rs`, `src/serve/{admission,paged,loader/admission}.rs`,
  `examples/serve/{args,cli,main,paged_startup}.rs`):
  - Compacts global NoPE full-causal layers (`!is_swa`) into `PagedKvPool` while keeping 3:1
    interleaved-RoPE SWA layers (`is_swa`) in per-slot bounded dense rings (`PagedSeq::swa`,
    `paged_swa_ring_rows(W, prefill_chunk)` = `W + prefill_chunk` 64-row aligned, 1024 default
    when unset), reusing `SwaBatchState` and `FastFlashDecodeBatch` for eligible Fast GPU
    `B >= 2` decode with zero `unsafe` and zero new Metal kernels. Preserves post-embedding
    parameterless RMSNorm, all three `attn_gate` variants (fused, separate, folded) with separate
    `dt`-rounded `sigmoid_f32` gate multiplication, `muse::norm_pair`, and active LoRA adapters.
  - Routes multi-row `ExecMode::Exact && AttnImpl::Exact` global prefill through
    `PagedBatchWriteTx::write_and_attend_layer_exact_full_causal` /
    `PagedKvPool::attend_dense_exact_causal_slot` so masked future non-finite `V` values propagate
    identically to contiguous `KvCache` (`0-ULP` `GPU == CPU == contiguous` on `Exact` and `Flash`).
  - Normalizes `--kv-quant auto` to dense (`None`) under `--paged-kv` and enforces header-only
    pre-load validation, O(1) checked budget parity (`muse_paged_local_bytes_checked` +
    `muse_paged_exact_global_workspace_bytes_checked` honoring `--f32-residual`, `exec_mode`, and
    explicit `--attn`), standalone `--mem-budget` / pre-load admission (`precheck_muse_paged`),
    and pre-bind router preload admission (`precheck_router_muse_paged_preload`). Refuses dynamic
    RoPE, all-SWA configs with zero global NoPE layers, explicit quantised/sealed/sparse global
    KV, image tokens, and malformed GGUF geometry fail-closed.
    [Muse-Glimmer contract](docs/FP_CONTRACT_MUSE_GLIMMER.md#24-dense-paged-kv-serve---paged-kv) ·
    [KV contract](docs/fp-contract/kvcache.md#paged-kv-pool) ·
    [Serving reference](docs/SERVE_REFERENCE.md#overview--flags)

- APNG animation support for local `rustymetal embed --video-frames` and HTTP
  `POST /v1/embeddings` (`/embeddings`, plus `POST /api/embed` on standalone bidirectional
  encoder servers) `video_frames` across decoder, encoder, and router servers
  (`crates/rustymetal/src/video/apng.rs`, `src/video/apng/{inflate,raster}.rs`, `src/video.rs`,
  `src/video/file.rs`, `src/serve/{embed_parse,media}.rs`, `src/vision/media_frames.rs`,
  `examples/embed.rs`):
  - A pre-IDAT `acTL` declaring at least two frames selects the strict APNG decoder; HTTP accepts
    `data:image/png;base64,...` or `data:image/apng;base64,...` as the sole entry in its
    `video_frames` part (and as the sole `--video-frames` entry on CLI). Explicit `image/apng`
    requires a valid 1–32-frame APNG, while `image/png` keeps the still IDAT path in still slots
    and for one-frame clips in frame lists (`image/apng` in image slots and `data:video/{png,apng}`
    are refused).
  - Validates the APNG container and every displayed frame's zlib stream without raster allocation
    under bounded caps (`<= 16 MiB` encoded, `<= 4 MiB`/frame, `<= 32` frames, `<= 2048` px/edge,
    `<= 2,097,152` px/canvas, `<= 8,388,608` total pixels, `<= 8192` chunks, and `<= 64 MiB` live
    preparation memory including RGBA8 canvas and `PREVIOUS` snapshot), sharing the process-wide
    `256 MiB` `VideoPrepLease` pool (`HTTP 429 rate_limit_error` + `Retry-After: 1` when full).
  - Composites frame rectangles onto a transparent-black RGBA8 canvas (five PNG filters including
    `Average` and `Paeth`, Adam7, `tRNS`, `SOURCE` and WebP integer `OVER` via `src_over`, and
    `NONE`/`BACKGROUND`/`PREVIOUS` disposal with first-frame `PREVIOUS` acting as `BACKGROUND`),
    emits RGB8 canvases before disposal, keys frames via
    `sha256(b"rmx-apng-anim-frame-v1\0" || file_sha256 || (i as u32).to_le_bytes())`, and matches
    ordered lossless PNG canvases at `0 ULP` in Exact mode including cold replay.
    [CLI reference](docs/CLI_REFERENCE.md#rustymetal-embed) ·
    [Serving reference](docs/SERVE_REFERENCE.md#multimodal-embeddings) ·
    [Vision notes](docs/VISION.md) ·
    [Audio/multimodal contract](docs/FP_CONTRACT_AUDIO_MULTIMODAL.md#3-multimodal-inputs_embeds-splicing--post-splice-readout-tier-t2)

- GIF87a/89a animation support for local `rustymetal embed --video-frames` and HTTP
  `POST /v1/embeddings` (`/embeddings`, plus `POST /api/embed` on standalone bidirectional
  encoder servers) `video_frames` across decoder, encoder, and router servers
  (`crates/rustymetal/src/video/gif.rs`, `src/video.rs`, `src/video/file.rs`,
  `src/serve/embed_parse.rs`, `src/vision/media_frames.rs`, `examples/embed.rs`):
  - Two reachable image descriptors select the strict GIF animation decoder (single-frame GIFs
    stay on the still-image path; standalone GIFs continue to use frame zero). Validates the
    entire container and LZW stream before raster allocation under bounded caps (`<= 16 MiB`
    encoded, `<= 4 MiB` per frame, `<= 32` frames, `<= 2048` px/edge, `<= 2,097,152` px/canvas,
    `<= 8,388,608` total pixels, `<= 1024` blocks, `<= 131,072` sub-blocks, and `<= 64 MiB`
    live preparation memory including canvas and disposal-3 snapshot).
  - Composites full RGB8 logical-screen canvases in file order with transparency, interlacing,
    and disposal methods 0–3 (ignoring delays and loop counts), keys animation frames via
    `sha256(b"rmx-gif-anim-frame-v1\0" || file_sha256 || (i as u32).to_le_bytes())`, requires
    `data:image/gif;base64,...` as the sole entry in its HTTP `video_frames` part (and as the
    sole `--video-frames` entry on CLI), shares the process-wide `256 MiB` `VideoPrepLease` pool
    (`HTTP 429 rate_limit_error` + `Retry-After: 1` when full), and matches ordered lossless PNG
    canvases at `0 ULP` in Exact mode including cold replay.
    [CLI reference](docs/CLI_REFERENCE.md#rustymetal-embed) ·
    [Serving reference](docs/SERVE_REFERENCE.md#multimodal-embeddings) ·
    [Vision notes](docs/VISION.md) ·
    [Audio/multimodal contract](docs/FP_CONTRACT_AUDIO_MULTIMODAL.md#3-multimodal-inputs_embeds-splicing--post-splice-readout-tier-t2)

- Fast-tier dense paged KV for text-only Nemotron-H and Nemotron-H-MoE with full-causal NoPE
  attention (`crates/rustymetal/src/kvcache/pool/geom.rs`, `src/nemotron_h/paged_forward.rs`,
  `src/serve/paged.rs`):
  - Enables `ExecMode::Fast` dense unquantised `--paged-kv` (with `--attn exact`, `--attn flash`
    failing closed above `D = 512`, or `--attn auto` -> `flash` when `D <= 512` and `exact` above
    `D = 512`, with automatic T2 fallback at the selected attention implementation for head dimensions
    lacking a Fast paged kernel), skipping explicit per-block materialization at commit when
    `counts <= 1` and `m_tot <= FAST_NORM_PAIR_MAX_ROWS = 16` (giving a single eval flush on
    resident Fast decode, while offloaded MoE layers still evaluate routing inputs during forward
    before the final commit eval, and multi-token prefill/larger batches stay block-materialized).
  - Updates the non-dense refusal to `"--paged-kv: Nemotron-H Mamba2 requires dense unquantised KV"`
    and validates `kv_spill` before paged pool budget and allocation.
    [KV contract](docs/fp-contract/kvcache.md#hybrid-recurrent-paging) ·
    [Nemotron-H contract](docs/FP_CONTRACT_NEMOTRON_H.md#4-not-supported) ·
    [Serving reference](docs/SERVE_REFERENCE.md#overview--flags)

- Bounded single-stream baseline Motion JPEG AVI 1.0 support on HTTP `POST /v1/embeddings`
  (`/embeddings`, plus `POST /api/embed` on standalone bidirectional encoder servers)
  `video_frames` across decoder, encoder, and router servers, plus structured encoded-video
  refusal on non-embedding handlers that reach the video check
  (`crates/rustymetal/src/serve/{embed_parse,media,encoder,router_serve}.rs`,
  `crates/rustymetal/src/serve.rs`, `crates/rustymetal/src/video.rs`,
  `crates/rustymetal/src/video/lease.rs`):
  - Accepts at most one `data:video/x-msvideo;base64,...` clip per request under the existing
    AVI bounds (`<= 16 MiB` decoded checked pre-decode, `<= 4 MiB`/sample, `<= 2048` px/edge,
    `<= 2,097,152` px/frame, `<= 1024` RIFF chunks, `<= 64 MiB` preparation) and combined
    request caps (`<= 32` frames, `<= 8,388,608` total pixels), governed by a process-wide
    `256 MiB` (`4 × 64 MiB`) `VideoPrepLease` pool (`HTTP 429 rate_limit_error` when full).
  - Checks expanded sequence length and encoder batch limits before pixel decode, decodes the
    full clip before reserving `MediaStore` handles or preparing sibling parts, matches ordered
    JPEG embeddings at `0 ULP` in Exact mode, and returns HTTP 400 in native error format on
    causal/router non-embedding routes (including causal/router `/api/embed`) and standalone
    encoder `/v1/rerank` (`/rerank`), while preserving `--embeddings` / embeddings-only HTTP 400
    and standalone encoder control-lane HTTP 400/404 precedence.
    [Serving reference](docs/SERVE_REFERENCE.md#multimodal-embeddings) ·
    [Audio/multimodal contract](docs/FP_CONTRACT_AUDIO_MULTIMODAL.md#3-multimodal-inputs_embeds-splicing--post-splice-readout-tier-t2)

- Slice 3 dyadic sparse sealed-KV GPU `sub16` routing, single-pass GPU summary sync, and cached
  GPU per-block moments (`crates/kernels/src/msl/fast/dyadic_sub16_t1.metal`,
  `crates/kernels/src/msl/fast/flash_decode_dyadic_tq4_t1.metal`,
  `crates/rustymetal/src/kvcache/tq4/dyadic/{sub16_ops,metal_ops,attention,mod}.rs`,
  `crates/rustymetal/src/offload/cli.rs`, `crates/rustymetal/examples/kv_quality/main.rs`):
  - Adds single-pass GPU sync (`t1_tq4_dyadic_sync_range`) computing 4×16-token post-RoPE `F16`
    sub-means and pre-RoPE `(kmean, km2, vmean)` `F32` block moments on GPU, cutting 128K Gemma 4
    summary sync from `24.97 s` to `0.237 s` (`105×`).
  - Caches per-block moments on GPU (`gpu_block_moments`) indexed directly by `ids[j]` inside
    `t1_tq4_dyadic_attend` (`RxDyadicAttn` stays 44 bytes, `<= 3,174 B` SRAM, 0 spills), removing
    the per-token `t1_tq4_dyadic_block_moments` dispatch and scratch buffer.
  - Adds KV-head-shared multi-TG `sub16` routing (`t1_tq4_dyadic_score_sub16_kv`,
    `t1_tq4_dyadic_res_lse`, `t1_tq4_dyadic_pool_lse`) supporting `1:1` / tile-grouped (`sub16`)
    and `4:1` GQA Tail-Anchored LSE-Max (`sub16-g4`) alongside legacy `simhash`
    (`DyadicRouterMode`, exposed via `--kv-sparse-router <sub16|sub16-g4|simhash>` in
    `examples/kv_quality`). All 65 contiguous `t1_tq4_dyadic_*` pipelines pass `spillcheck --ratchet`
    with 0 register spills.
  - Live 128K Gemma 4 26B-A4B `Q4_0` snapshot decode tail: `k=32` mean KL `0.9445 -> 0.3742`
    (`-60%`), max KL `7.959 -> 1.952` (`-75%`), `> 1 nat` `18/63 -> 6/63` at `71.8 tok/s` (within
    `0.46 ms/tok` of legacy SimHash); `k=64` mean KL `0.3524`, max KL `1.746`, `90.5%` argmax
    agreement (matching Dense TQ4) at `63.4 tok/s`.
    [KV contract](docs/fp-contract/kvcache.md#dyadic-welford-sparse-sealed-kv-t1-metal-decode) ·
    [Performance notes](docs/PERFORMANCE_NOTES.md#dyadic-sparse-sealed-kv-slice-3-128k-gemma-4-december-2026)

- `examples/kv_quality` snapshot capture/replay, offline dyadic router ablations, and exact CPU
  TQ4 oracle block-mass diagnostics (`--save-snapshot`, `--load-snapshot`, `--reuse-summaries` /
  `--rebuild-summaries`, `--ablation`, `--diagnose-pos`, `--diagnose-out`, `--dump-kl`, with
  4-phase decode-tail timing), backed by `#[doc(hidden)]` `KvCache` snapshot (`RMXKVSN1`), dyadic
  summary sidecar (`RMXDYSM1`), ablation, and diagnostic helpers.
  [CLI reference](docs/CLI_REFERENCE.md#52-benchmark--diagnostic-tools-rustymetal-subcommand--examples)

### Changed

- Published the v0.5.4 M3 Ultra 14-model benchmark matrix (`3a2544c4`) to the leaderboard
  `/llms.txt` and `/llms-full.txt` feeds (`V054_FULL_BENCHMARK`) and `README.md`, and bumped the
  leaderboard UI telemetry badge to `v0.5.4 // TELEMETRY`
  (`site/leaderboard/{lb_server.py,test_lb_server.py,web/index.html}`, `README.md`).

- External vision and audio projectors (`--mmproj`) now validate headers unmapped at attach and
  materialize weights lazily on first encode (`crates/rustymetal/src/vision/{lazy,weights,media,gemma,glimmer,llama4,pixtral,qwen}.rs`,
  `src/vision.rs`, `src/audio/{mod,whisper}.rs`, `src/gguf/{split,scale}.rs`, `src/gguf.rs`,
  `src/preflight.rs`, `tests/multimodal/lazy_mmproj.rs`):
  - `vision::attach`, `vision::load_store_for_encoder`, `audio::attach`, `audio::attach_to_store`,
    and `audio::load_store_for_encoder` read single and split-shard GGUF tensor directories without
    mapping (`gguf::read_split_tensor_header`) and run all metadata, activation/rotary, tensor
    shape/dtype/data-section-bound (`vision::weights::HeaderWeights`), projection-width, token-limit,
    and tokenizer-marker checks (plus Llama 4 host separator capture) before any weight mapping.
    `preflight::gguf_bytes_split` uses the same unmapped split header reader first (falling back to
    `Gguf::open_header_only` only beyond the bounded reader's limits), preserving the existing
    admission budget (`mmproj_bytes_budget`).
  - `MediaStore` request planning and preparation (`plan`, `prepare`, `plan_audio`, `prepare_audio`)
    stay weight-free; the first encode (`ensure`, `encode_image`, `ensure_audio`, `encode_audio_pcm`,
    `encode_audio_mel`) materializes projector weights via retryable single-flight `LazySlot` loading
    (`vision/lazy.rs`, `MappedWeights`), fails closed without marking the slot loaded if, after
    eager reload and reapplying any vision token limits, the compared `VisionConfig` (with
    `mean`/`std` compared by `f32::to_bits`) or `AudioConfig` plus positional row count differs
    from attach (`"mmproj: vision configuration changed after attach"` /
    `"mmproj: audio configuration changed after attach"`), and matches eager encodes at `0 ULP`
    (`to_bits()`) in Exact mode for matching projector files, backend, inputs, token limits, and
    host separator rows where applicable (pinned for tiny Qwen3-VL and Whisper on GPU in
    `tests/multimodal/lazy_mmproj.rs`). Adds `MediaStore::{is_vision_loaded, vision_resident_bytes, is_audio_loaded, audio_resident_bytes}`.
    [Vision notes](docs/VISION.md#54-prompt--prefix-cache-persistence-and-request-limits) ·
    [Serving reference](docs/SERVE_REFERENCE.md#image-and-audio-input---mmproj) ·
    [Mapped weights](docs/MAPPED_WEIGHTS.md#loading-flags) ·
    [Audio/multimodal contract](docs/FP_CONTRACT_AUDIO_MULTIMODAL.md)

- T1 `D = 512` packed-Q8 FlashDecoding ordinary-spill cleanup, dense batched shader split, and
  `bench_flash --q8` (`crates/kernels/src/domains.rs`,
  `crates/kernels/src/msl/fast/{flash_decode_t1,flash_decode_batch_t1}.metal`,
  `crates/kernels/tests/fixtures/spillcheck/Apple M3 Ultra__26C62__f16-1_bf16-1_metal4-1_tensor-0.tsv`,
  `crates/rustymetal/examples/bench_flash.rs`,
  `crates/rustymetal/tests/fast_t1_moe/{flash_q8_d512,kernels,main}.rs`):
  - Adds a register-resident `IS_Q8 && D == 512u` branch in `flash_decode_t1.metal` (`t1_q8_code`
    plus group-64 affine metadata reuse across each lane's two dimensions per group, `unroll_count(4)`
    K-group loop preserving ordered FMAs, and unrolled V recurrence with fused `fma(s, q, b)`), and
    extracts the unchanged pointer-array dense batched `t1_attn_flash_decode_batch_*` kernels into
    `flash_decode_batch_t1.metal` (`Domain::FastAttn`) to stay under the Metal source cap.
  - Clears ordinary lane-register spills (`0x11 -> 0x10`, `<= 16 KiB` static SRAM) on
    `t1_attn_flash_decode_q8_d512_{bf16,f16,f32}` in the checked-in Apple M3 Ultra `spillcheck`
    baseline, and splits the D512 Q8 reflection, direct/split-K dispatch boundary matrix, masked
    K/V NaN isolation, and fused-affine-value tests into `tests/fast_t1_moe/flash_q8_d512.rs`.
  - Adds `--q8` to `examples/bench_flash.rs` (requiring `--fast --flash-only`, matching Q/KV input
    dtypes, `D in {64, 128, 256, 512}`, and `Tq <= 15`, exiting `2` on usage errors including
    `--q8=...`, and reporting `fast_flash_q8` min/median/p95 microseconds).
    [Flash KV contract](docs/FP_CONTRACT_FLASH_KV.md#fast-split-k-flashdecoding-bounds) ·
    [CLI reference](docs/CLI_REFERENCE.md#52-benchmark--diagnostic-tools-rustymetal-subcommand--examples)

- Direct F32 and bucketed F16/BF16 Q6_K MoE gate/up activation spill cleanup
  (`crates/kernels/src/domains.rs`,
  `crates/kernels/src/msl/fast/{moe_qmv_t1,moe_bucket_qmv_t1,moe_bucket_act_spec_t1}.metal`,
  `crates/kernels/tests/fixtures/spillcheck/Apple M3 Ultra__26C62__f16-1_bf16-1_metal4-1_tensor-0.tsv`,
  `crates/rustymetal/tests/fast_t1_profiled/moe_q6k_act.rs`):
  - Adds `T1MoeQ6KSegment` / `T1MoeQmvActLoop<float, T1GgufQ6K, false>` (`moe_qmv_t1.metal`) and
    `moe_bucket_act_spec_t1.metal` (`Domain::FastMoe`: `T1BucketActQ6K<T>`,
    `T1BucketActQ6KRem1<T>`, `T1BucketActQ6KSplit<T>`, and `T1BucketActMulti<T, T1GgufQ6K>` with
    `SPLIT_COLS = true` for `half` and `bfloat`) decoding verbatim 210-byte (`105`-`ushort`) Q6_K
    super-blocks in 16-element segments with `(f32(q) - 32.0f) * (f32(d) * f32(sc))`, keeping the
    4-row chunk (`ROW_CHUNK = 4`) on F16 and BF16 bucketed gate/up QMV and completing column 0's K
    pass, `simd_sum`, and lane-0 store before column 1 on multi-row chunks (`rem >= 2`).
  - Clears lane-register spills (`0x11 -> 0x10`) with zero static threadgroup memory on
    `t1_moe_gguf_qmv_act_q6_k_f32`, `t1_moe_gguf_bucket_qmv_act_q6_k_f16`, and
    `t1_moe_gguf_bucket_qmv_act_q6_k_bf16` on the checked-in Apple M3 Ultra `spillcheck` baseline
    (leaving direct F16/BF16, bucketed F32, and other bucketed candidates on their existing
    schedules), and pins SwiGLU/GeGLU/OAI SwiGLU parity, split expert views, centered-code outlier
    masking, signed infinities/NaN/canonical OOB qNaN, and the `seg >= 32` second lane iteration
    (`K = 768`).
    [MoE contract](docs/fp-contract/moe.md#fast-q6_k-gateup-qmv)

- Bucketed Fast GGUF MoE activation epilogue spill cleanup & Q4_0 parity pinning
  (`crates/kernels/src/msl/fast/moe_bucket_qmv_t1.metal`,
  `crates/kernels/tests/fixtures/spillcheck/Apple M3 Ultra__26C62__f16-1_bf16-1_metal4-1_tensor-0.tsv`,
  `crates/rustymetal/tests/fast_t1_moe/kernels.rs`,
  `crates/rustymetal/tests/fast_t1_profiled/moe_q40_and_bucket.rs`):
  - Moves OAI SwiGLU bias and output row-index loads into the lane-zero epilogue (`T1BucketActOai`)
    and extracts `T1BucketActMulti`, keeping Q4_0 on the generic 16-element accumulation schedule
    while ratcheting five Apple M3 Ultra bucketed gate/up QMV pipelines
    (`t1_moe_gguf_bucket_qmv_act_{iq2_xs,iq3_s,iq3_xxs}_f16`, `_ptq1_0_f32`, `_q2_0_f32`) to zero
    lane-register spills (`0x11 -> 0x10`).
  - Pins `t1_moe_gguf_bucket_qmv_act_q4_0_*` across SwiGLU, GeGLU, and OAI SwiGLU (`0-ULP`
    repeat/singleton/split-view invariance, T1-vs-T2 bounds, massive-activation outlier masking,
    and GeGLU broadcast special values).
    [MoE contract](docs/fp-contract/moe.md#fast-bucketed-q4_0-gateup-qmv)

- Lagrangian dual-LRU KV spill cold-admission cap, pure admitted-cold price feedback, and
  pre-encoding full-backing guard (`crates/rustymetal/src/kvcache/tq4/paged_sealed/lru_dual.rs`,
  `crates/rustymetal/src/kvcache/pool.rs`, `crates/rustymetal/src/kvcache/pool/attend.rs`,
  `crates/rustymetal/src/serve/paged/spill.rs`):
  - Resets `DEFAULT_PI_INIT` from `2.0` to `0.0` (`+0.0f32`, `0x0000_0000`; default
    `lambda_0 = 0x3e19_999a`), caps per-step `cold_faults` admissions to
    `A = min(gpu_pages, max(kappa, DEFAULT_COLD_ADMISSION_CAP))` (`DEFAULT_COLD_ADMISSION_CAP = 5`)
    while retaining full attention selection, `selected_votes`, uncapped `misses` (`M_union`), and
    full cold-union exclusion from `deferred_prefetch`, and drives `next_pi` strictly from pure
    admitted cold faults `M_admitted = cold_faults.len()` (`max` default positive `raw_delta` of
    `0.75`, `0x3f40_0000`, at `A = 5`, `kappa = 2`, `eta = 0.25`).
  - Verifies full in-place sealed GPU backing (`PagedKvPool::has_full_sealed_gpu_backing`) in
    `build_spill_routes` before GPU encoding when capped routing is active (`top_k > 0` with
    sparse metadata), returning
    `Error::Internal("capped KV spill admissions require full sealed GPU backing")` if absent.
    [KV contract](docs/fp-contract/kvcache.md#tiered-sealed-page-spilling-lagrangian-dual-lru--v4-to-v2-down-tiering)

- `POST /v1/responses` now rejects `kv_spill_escalate_exact: true` without `previous_response_id`
  with HTTP 400 `"kv_spill_escalate_exact requires previous_response_id"` instead of silently
  ignoring it, and radix prefix exports (`export_shared_prefix` / `export_shared_from_snapshot` /
  `export_shared_stateless_at`) now compact over-allocated full-attention float K/V and
  `qwen4_idx_k` / `mla_kv` stores to `0..prefix_len` while preserving SWA ring sharing
  (`crates/rustymetal/src/serve/responses.rs`, `crates/rustymetal/src/kvcache/shared_trunk.rs`).
  [Serving reference](docs/SERVE_REFERENCE.md#openai-responses-api) ·
  [KV contract](docs/fp-contract/kvcache.md#shared-radix-kv-trunk)

- `DyadicSparseConfig::new` (and `--kv-sparse-top-k` across CLIs) now defaults to
  `DyadicRouterMode::Sub16` (previously `SimHash`) and `DyadicDeltaMode::Off` (previously
  `DiagClamped`).
  [KV contract](docs/fp-contract/kvcache.md#dyadic-welford-sparse-sealed-kv-t0-reference)

- Eligible Q4_0 weights now map directly from their GGUF file and stream verbatim into SSD
  offload arenas. Copied weights use the same 18-byte block layout. Gemma 4 and DeepSeek-family
  fused expert weights copy both halves when a half starts outside Metal's 4-byte binding
  alignment. Exact arithmetic and the dedicated Fast decode schedule keep their existing order.
  [Mapped weights](docs/MAPPED_WEIGHTS.md)

### Fixed

- `scripts/bench_matrix.py` (`timed`) now uses a baseline-relative swap kill ceiling of
  `max(30.0, start_swap + 16.0)` GB (reporting the start swap on kill) so pre-existing cold idle
  swap above 30 GB does not false-kill runs (`scripts/bench_matrix.py`,
  `scripts/test_bench_matrix.py`).
  [Performance matrix](docs/PERFORMANCE_MATRIX.md#reproduce)

- Metal buffer/filemap hygiene, multimodal `Skip` barriers, and serving `loop_depth` / reasoning
  cache scope isolation (`crates/metal/src/{block,buffer,device,lib,linux_stub,sys,sys_linux}.rs`,
  `crates/rustymetal/src/{alloc,array,eval,filemap,safetensors,nn/weights,finetune/export}.rs`,
  `crates/rustymetal/src/wsp/{detach,encoder,encoder_ops,mutate}.rs`,
  `crates/rustymetal/src/serve/{lora_set,engine/admit,batch_prefill,radix,chat/reasoning_*}.rs`):
  - Added `HostMem::protect_read_only()` (`mprotect(PROT_READ)`) and zero-copy shared read-only
    buffers (`Device::new_buffer_no_copy_shared`, `StorageKind::SharedHostReadOnly`) so
    `filemap::finish_read` shares one `Arc<HostMem>` between host reads and Metal without cloning
    file bytes; enforced read-only write refusal on `Buffer`/`Storage` and guarded in-place
    donation, projection fusion, and WSP detachment/exclusivity on `is_immutable_backing()` /
    `is_immutable_weight()`.
  - Added `filemap::OpenBarrier` (`BarrierKind::{HostPle, Skip}`): `Weights::open_dir` skips
    100%-multimodal indexed shards and excludes skipped multimodal spans (`audio_tower.`,
    `embed_audio.`, `vision_tower.`, `embed_vision.`, `multi_modal_projector.`) from Metal windows
    and `--no-mmap` reads with fail-closed `locate`/`slice`/`ple_bytes` checks, while
    `Weights::open_dir_all` preserves full multimodal passthrough in `finetune::export`.
  - Scoped `ReasoningCache` entries by `(scope_hash, prefix_hash, visible_hash)` using
    `AdapterSetKey::scope_hash()` (`rustymetal-adapter-scope-v1\0` over active `--lora` scales,
    static `wsp-lowrank-edit-v1` overlay, and request-local `loop_depth`), salted `AdapterSetKey`
    with `loop_depth` (normalizing `loop_depth` in `LoraBank::resolve`), and bypassed slot/radix
    prefix reuse, prefix/anchor publication, reasoning rewind/replay, response anchors, and
    prefix-break diagnostics for `loop_depth` requests.
  [Mapped weights](docs/MAPPED_WEIGHTS.md) ·
  [Serving reference](docs/SERVE_REFERENCE.md#prompt-cache-isolation-reasoning-policy--diagnostics) ·
  [WSP contract](docs/FP_CONTRACT_WSP.md#91-ownership-detach--exclusivity-wspdetach-wspmutate) ·
  [Encoder contract](docs/FP_CONTRACT_ENCODERS.md#8-encoder-weight-space-patching-wspencodereditsession)

- `daemon start` (`up`) and `daemon restart` now refuse `--video-frames` / `--video-frames=...`
  after `--` with exit `2` (`unknown flag --video-frames`) before loading `config.json` or
  creating the daemon state directory, and `daemon start --help` points to
  `rustymetal embed --video-frames PATH` (`crates/rustymetal/src/bin/cli/daemon.rs`,
  `src/bin/cli/daemon/state_json.rs`).
  [Daemon CLI](docs/CLI_REFERENCE.md#96-rustymetal-daemon-up-down)

- Synced `--kv-sparse-delta` CLI help defaults to `off` in `generate`, `serve`, and `bench`,
  and published the approved Gemma 4 26B-A4B `Q4_0` 128K sparse sealed KV benchmark to the
  leaderboard `/llms.txt` and `/llms-full.txt` feeds alongside the `v0.5.3` telemetry badge
  (`crates/rustymetal/examples/{generate,serve}/cli.rs`, `src/bin/cli/bench.rs`,
  `site/leaderboard/{lb_server.py,web/index.html}`).

- Eliminated register spill in `t1_tq4_sealed_decode_d128_f32_kvbf16_shared_dense`
  (`crates/kernels/src/msl/fast/flash_decode_sealed_tq4_t1.metal`,
  `crates/kernels/src/bin/spillcheck/inventory.rs`): specialized directly for `p.tq == 1` with
  2-pair query-sharded packed-V accumulation (`<= 6 KiB` static SRAM, `0` register spills) and
  `device const RxSealedAttn&` across all 17 contiguous sealed decode pipelines, and added all 29
  contiguous `t1_tq4_sealed_{decode,merge}` pipelines to `spillcheck --ratchet` (1,139 M3 Ultra
  pipelines, all 17 decode pipelines ratcheted at `0x00`).
  [KV contract](docs/fp-contract/kvcache.md#sealed-block-h64-global-kv)

- Configuration precedence, CLI validation, and yield signal hardening
  (`crates/rustymetal/examples/serve/main.rs`, `src/serve/config.rs`, `src/bin/cli/config.rs`,
  `src/bin/cli/launch.rs`, `src/bin/cli/tune/mod.rs`, `src/lora/yield_ctl.rs`):
  - Enforced `serve --models-config` API key precedence (`CLI --api-key > non-empty JSON api_key > non-empty RUSTYMETAL_API_KEY`), treating an empty JSON `"api_key": ""` as unset so it falls back to `RUSTYMETAL_API_KEY`.
  - Merged router JSON `cpu` and `exact` per-model overrides over `defaults` before normalizing, refusing effective `cpu: true` with `exact: false` and allowing per-model `cpu: false` to override `defaults.cpu: true`.
  - Skipped parsing `RUSTYMETAL_PORT` in `config::resolve_with` when an explicit CLI `--port` is supplied, and accepted inline `--flag=value` syntax on `rustymetal launch` value-taking options (rejecting `=value` on boolean/special flags).
  - Refused `rustymetal tune --recalibrate` combined with `--no-tune-profile`/`--no-autotune` (exit `2`), preserving refusal precedence (`--exact`/`--t2`/`--cpu` > `--recalibrate` + legacy hill-climber options > `--recalibrate` + `--no-tune-profile`/`--no-autotune`).
  - Restricted `YieldController::path_signals_yield` to regular files and non-empty directories (`meta.is_file()`), ignoring special files such as device nodes.
  [CLI reference](docs/CLI_REFERENCE.md) · [Serving router](docs/SERVE_ROUTER.md)

- `KvCache::read_state_versioned_with_legacy` now invalidates cached dyadic sparse summaries on
  state/snapshot restore (`crates/rustymetal/src/kvcache/persist.rs`).

## [0.5.3] - 2026-12-27

### Added

- Classic absorbed MLA sparse KV (`--kv-sparse-top-k`) now runs on the GPU end to end: page
  seals and the retained-moment tree are built on the GPU, and routing is parallel. On Apple9
  and newer, the eight-head `simdgroup_matrix` gather (`t1_mla_dyadic_mm_*`) supports aligned
  F16 or BF16 latents with matching or F32 queries. The scalar GPU gather handles the other
  supported cases. On GLM-4.7-Flash at 32K context (`k=32`, M3 Ultra) decode rises from 4.5
  to 57.7 tok/s and attention falls from 211 ms to about 5.2 ms per token. Dense attention on
  the same build decodes at 40.0 tok/s (12.9 ms attention, 2.00 GB KV), so sparse is about
  1.4x faster at 32K. Growth from 4K to 32K is about 0.2 ms per token for sparse.
  [KV contract](docs/fp-contract/kvcache.md)

- `serve --paged-kv` and router `paged_kv` support Qwen3.5 hybrid, LFM2, and LFM2-MoE with
  uniform full-causal attention layers. The page pool holds only attention layers, and each
  sequence commits its recurrent state with its KV pages. Prefix reuse requires an exact cached
  anchor. [KV contract](docs/fp-contract/kvcache.md#hybrid-recurrent-paging)
- `POST /v1/responses` and `POST /v1/messages` accept `input_audio` and `audio_url` WAV parts,
  including tool-output arrays, mixed-media prompts, and JSON or SSE output. Responses turns
  with fresh or inherited audio require explicit `store: true` or `store: false` and can
  continue from `previous_response_id`. Both token-count routes reject audio.
  [Serving reference](docs/SERVE_REFERENCE.md#image-and-audio-input---mmproj)
- The Apple silicon release suite runs `spillcheck --ratchet`. It checks both Metal register-spill
  flags against the baseline for the GPU, macOS build, and capability tuple, and enforces the
  existing static threadgroup memory limit for dyadic and page-moments pipelines.
  [Developer checks](docs/developing.md#checks)

- `rustymetal serve --fuse-adapter DIR` and router `models[].fuse_adapter` merge one
  PEFT-style LoRA/DoRA adapter into a supported dense float base at load, preserving weight dtypes.
  Decoder `GET /props` reports fused adapter metadata. Slot saves and the disk prompt cache
  include an adapter content tag in their model identity.
  [Serving reference](docs/SERVE_REFERENCE.md#overview--flags) ·
  [Router](docs/SERVE_ROUTER.md#--models-config-json)

- Paged KV `--attn flash` across Exact/CPU and Fast GPU (`crates/kernels/src/msl/flash_attention_paged.metal`, `crates/kernels/src/{domains,lib,params_paged}.rs`, `kvcache/{paged_flash,paged_ops,pool/attend,pool/batch,tq4/mod}.rs`, `eval/{cpu,fast_attn_paged,gpu,profile}.rs`, `array/prim.rs`, `fuse/codegen.rs`, `grad.rs`, `nn/paged_forward.rs`, `serve/{paged,profile}.rs`, `examples/serve/{cli,main}.rs`):
  - Adds T2 online-softmax paged FlashAttention (`Prim::FlashAttentionPaged { scale_bits, block_size, max_tk }`, `prim_code = [66, 0]`, `Array::try_flash_attention_paged`, `FlashPagedParams` 44-byte ABI, lazy `Domain::FlashPaged`, 75 pipelines across `f32`, `f16`, `bf16`, `f32_kvf16`, `f32_kvbf16`, `D <= 512`, `0-ULP` GPU == CPU == contiguous `try_flash_attention`) with `Tq <= 4` split-segment decode reusing `flash_combine_{f32,f16,bf16}`, `Tq > 4` register-tiled prefill (`<= 20.9 KiB` SRAM), `reference::flash_attention::flash_row_segments` CPU twin, and fail-closed `D > 512` and autodiff guards.
  - Unlocks `--attn flash` and `--attn auto` (resolving to `flash` on Fast GPU when `head_dim <= 512`, and `exact` under `--exact`/`--t2`/`--cpu`) across `serve --paged-kv`, router `paged_kv`, `LlamaModel::forward_batch_tokens_paged`, and `PagedKvPool`: extends `Prim::FastKvAttentionPaged` with `flash_fallback` (`"t1_attn_flash_paged_t2_flash_fallback"` -> `Prim::FlashAttentionPaged` vs `"t1_attn_flash_paged_t2_fallback"` -> `Prim::KvAttentionPaged`), routes Exact/CPU paged `Tq4`/`TqK8V4` Flash `Tq > 4` within `128 MiB` to `T2FlashPrefillDecoded` (else `KvTq4AttentionPaged`) and forwards `attn` on boundary-Q8 layers, and accepts `Exact` and `Flash` (`head_dim <= 512`) on Fast GPU sealed KV (`SealedTq4`/`TqK4V2`/`TqK3V2`).
    [KV contract](docs/fp-contract/kvcache.md#exact--cpu-paged-flash-attention-primflashattentionpaged) ·
    [Flash KV contract](docs/FP_CONTRACT_FLASH_KV.md) ·
    [Serving reference](docs/SERVE_REFERENCE.md#overview--flags) ·
    [Router](docs/SERVE_ROUTER.md#--models-config-json)
- Unified per-checkpoint Fast GPU profile wiring across `serve` (single-model and router `--models-config`), `generate`, and `bench` (`serve/profile/unified.rs`, `serve/{config,config/json_io,encoder,loader,profile}.rs`, `examples/{generate,serve}/{args,cli,main}.rs`, `bin/cli/{bench,tune/calibration}.rs`, `offload/cli.rs`):
  - Wires `UnifiedProfileStore`, bounded Fast GPU calibration (`LiveCalibrationModel` moved into shared `serve/profile/unified.rs`, covered by `policy::no_model_names_in_kv_policy`), and `apply_unified_profile_overrides` across `serve`, `generate`, and `bench` with full backward-compatible fallback to legacy schema-v2 `tune_profile.json` when no unified profile applies.
  - Exposes `--no-autotune` (alias for `--no-tune-profile`), `--autotune` (calibrate on cache miss), `--recalibrate` (force fresh calibration and atomic overwrite), and `--kv-sparse-delta off|diag|phase-smooth` (requiring `--kv-sparse-top-k`, default `diag`) across `serve` (plus router `--models-config` keys `no_tune_profile`, `autotune`, `recalibrate`, `kv_sparse_delta`), `generate`, and `bench`, while preserving strict zero-disk-I/O silent bypass under `--exact`/`--t2`/`--cpu`/`--no-tune-profile`/`--no-autotune` (even combined with `--recalibrate`), honoring empirical KL TQ4 rejection under `--kv-quant auto`, and refusing `--autotune` / `--recalibrate` on bidirectional encoders.
    [Serving tuning](docs/SERVE_TUNING.md#tier-t1-tune-profile) ·
    [CLI reference](docs/CLI_REFERENCE.md#11-rustymetal-generate-cli-reference) ·
    [Serving reference](docs/SERVE_REFERENCE.md#overview--flags) ·
    [Router](docs/SERVE_ROUTER.md#--models-config-json)
- Native `IQ1_S` (`file_type = 24`, `50 B / 256`, importance weights required) and `IQ1_M` (`file_type = 31`, `56 B / 256`, optional per-tensor weights) GGUF encoders plus exhaustive 26-format `reference::gguf_quant::quantize` dispatch (`reference::gguf_quant::{quantize_iq1_s, quantize_iq1_m}`, `crates/reference/src/gguf_quant/{iq1,iq2_tables}.rs`, `crates/reference/src/gguf_quant.rs`, `gguf_quantize.rs`, `gguf_quantize/plan.rs`, `examples/quantize.rs`):
  - Adds deterministic host T0 E8-lattice encoders reusing `IQ1S_GRID` via `Iq2Tables` (`max_tiers = 3`, zero duplicate grids) with `find_best_neighbour_iq1` (`iq1_find_best_neighbour2`) and a deterministic 3-way Bentley-McIlroy quicksort matching Homebrew `llama.cpp` 1.2.0 / `ggml` 1.3.0 (`libggml-base.1.3.0.dylib`) byte-for-byte, and removes the catch-all arm in `gguf_quant::quantize` so all 26 `GgufFormat` variants dispatch exhaustively.
  - Exposes `--type iq1_s|iq1_s_pure|iq1_m|iq1_m_pure` and `--tensor-type ...=iq1_s|iq1_m` (`K % 256 != 0` falls back to `IQ4_NL` when `K % 32 == 0`, else `F16`), enforces `--imatrix` upfront in `PlanOverrides::validate_imatrix` (including `--ple-only`), gates every tensor planned as `IQ1_S` (alongside `IQ2_XXS`/`IQ2_XS`, including `AttnOut -> IQ2_XXS` under non-pure `IQ1_M`) before `ReplacingFile::create` if per-tensor importance weights are absent, and matches `llama-quantize` 1.2.0 whole-file byte-for-byte across dense GQA/MHA and 8-expert MoE mixes.
    [IQ1 encoder contract](docs/FP_CONTRACT_GGUF_QUANT_IQ1.md) ·
    [Quantize CLI](docs/CLI_QUANTIZE.md#12-rustymetal-quantize--hf---gguf-conversion--llama-quantize-identical-quantiser) ·
    [Quantiser notes](docs/QUANTIZE.md)
- Sparse MoE Auto-Extents Slice 2a — quantized Core `--fast-train` `dX` VJP, Gemma 4 YOCO/PLE & `Qwen4` `hc = 4` prefix caching, and `--allow-quant-transfer` (`crates/kernels/src/msl/fast/{gguf_deq_t_t1,gguf_mm_t_t1,moe_mm_t_t1}.metal`, `crates/kernels/src/domains.rs`, `array/{prim,quant}.rs`, `eval/{fast_quant_t,quant,cpu,gpu,profile}.rs`, `grad.rs`, `moe/{dispatch,vjp,cpu}.rs`, `extent/{cli,compat,forward,mount,mount_io,rmstream,rmstream_aux,seal,study,trainer,trainer_io}.rs`, `nn/{extent_forward,extent_gemma4,extent_qwen4}.rs`, `qwen4/cacheless.rs`, `bin/cli/extent.rs`, `examples/{generate/cli,serve/cli,serve/main,bench_extent_stream}.rs`):
  - Unlocks quantized Core training (`Q4_K`/`Q4_0`/`MXFP4` by default, plus `--allow-t2-quant-backward` for additional T2-supported GGUF formats) on `extent init` / `extent step`, adding opt-in GPU-only `--fast-train` (`Prim::FastGgufMatmulT` / `Prim::FastGatherGgufMatmulT`, `t1_{gguf,moe_gguf}_mm_t_{q4_k,q4_0,mxfp4}_{bf16,f16,f32}`, `BM=32, BN_step=32, BK_out=64, NSG=4`, `<= 8,192 B` SRAM, canonical OOB `NaN`, deterministic T2 fallback on CPU / `!simdgroup_f16_f32` / other formats / unaligned `K_w`, echoing `"exec_mode":"fast_train"` in receipts while keeping prefix caching, anchors, exam, and T0 drift guards `Exact`/`T0`).
  - Extends `RMSTREAM` v1 (`extent/rmstream_aux.rs`, reserved header bytes `112..152` and 256B-aligned chunk aux offsets) to cache `<= 2` Gemma 4 YOCO donor `(K_d, V_d)` pairs + `ple_all[:, :, L_start..N, :]` and adds `Qwen4` (`qwen4exp`, `hc = 4`, `[B, S, 4, D]`) extent overlay forward, activation checkpoint replay, and `0..L_start` prefix caching (skipping Layer-2 `ple_store` reads when `L_start > 2`), matching uncached `0..N` forward/backward at `0-ULP`.
  - Adds opt-in `--allow-quant-transfer` on `generate`, `serve`, and `extent exam` matching quant-invariant `core_compat_sha256` across differently-quantized Cores (`RouterSymmetryTransform` symmetric `s_l R_l` base+extent router buffer scaling and unit-scale `fold_router_rotation_only_f32` at `seal --target-core`), plus the `bench_extent_stream` micro-benchmark.
    [Extent contract](docs/FP_CONTRACT_EXTENT.md) ·
    [QMatmulT contract](docs/FP_CONTRACT_QMATMUL_T.md) ·
    [CLI reference](docs/CLI_REFERENCE.md#910-rustymetal-extent) ·
    [Serving reference](docs/SERVE_REFERENCE.md#overview--flags)
- Sparse MoE Auto-Extents Slice 2b — `rustymetal extent compact` REAP-guided REM compaction (`bin/cli/extent_compact.rs`, `bin/cli/extent.rs`, `bin/rustymetal.rs`, `extent/{compact,compact_heal,compact_io,exam,receipt}.rs`):
  - Adds `rustymetal extent compact` to compact $N \ge 1$ sealed `.extent.gguf` sidecars into one denser `.extent.gguf` ($1 \le M_L < E_{\text{old}}(L)$, populating `extent.compacted_from`) under strict `core_fingerprint_sha256`, `MAX_EXPERTS`, `n_group` divisibility, non-`NVFP4` homogeneous `(L, role)`, and pre-load header validation (`precheck_compact_headers`, refusing to overwrite inputs or the Core).
  - Implements T2 `Exact` activation collection + host T0 `f64` REAP scoring (`reap-mean` / `reap-mass`, plain IEEE `f64` + `reference::ops::sqrt_f64`, or precomputed `--scores <file.json>` `rustymetal.extent.reap/1`), default `--no-heal` byte-exact `0`-FP-op raw slicing (`peak_metal_alloc_bytes == 0` with `--scores`), and `--heal` BF16 anchor-distillation (`L_dist = L_KL65 + L_mse` + `λ_feat * L_match` + `λ_router * L_router`, default local `imatrix` with `--no-imatrix` opt-out, `--quant` GGUF v3 seal) gated by T0 Core-drift exit-30 rollback leaving `--output` untouched on breach.
    [Extent contract](docs/FP_CONTRACT_EXTENT.md#7-rem-compaction-extent-compact-slice-2b) ·
    [CLI reference](docs/CLI_REFERENCE.md#910-rustymetal-extent)
- Native `IQ2_XXS` (`file_type = 19`, `66 B / 256`), `IQ2_XS` (`file_type = 20`, `74 B / 256`), `IQ2_S` (`file_type = 28`, default `IQ2_XS`), and `IQ2_M` (`file_type = 29`, default `IQ2_S`, `82 B / 256`) GGUF encoders plus non-pure `IQ3_XXS` `IQ2_S` promotion (`reference::gguf_quant::{quantize_iq2_xxs, quantize_iq2_xs, quantize_iq2_s}`, `crates/reference/src/gguf_quant/{iq2,iq2_tables,weighted}.rs`, `gguf_quantize.rs`, `gguf_quantize/plan.rs`, `examples/quantize.rs`):
  - Adds deterministic host T0 E8-lattice encoders deriving lazy `OnceLock` lookup and neighbour tables directly from `IQ2XXS_GRID` (`K = 2` tiers), `IQ2XS_GRID` (`K = 2` tiers), and `IQ2S_GRID` (`K = 1` tier), byte-identical to Homebrew `llama.cpp` 1.2.0 / `ggml` 1.3.0 (`libggml-base.1.3.0.dylib`).
  - Exposes `--type iq2_xxs|iq2_xs|iq2_s|iq2_m` (and `*_pure`) plus `--tensor-type ...=iq2_xxs|iq2_xs|iq2_s` (`K % 256 != 0` falls back to `IQ4_NL` when `K % 32 == 0`, else `F16`), enforces `--imatrix` upfront in `PlanOverrides::validate_imatrix`, gates every tensor encoded as `IQ2_XXS`/`IQ2_XS` (including default `IQ2_XS` tensors under `iq2_s`/`iq2_s_pure` and overrides) before writing if per-tensor importance weights are absent, matches `llama-quantize`'s raw `i_ffn_down < n_layer / 8` counter across dense and MoE models, and promotes `AttnQ` and non-8-expert `AttnK` to `IQ2_S` under non-pure `IQ3_XXS` for whole-file byte identity.
    [IQ2 encoder contract](docs/FP_CONTRACT_GGUF_QUANT_IQ2.md) ·
    [IQ3 encoder contract](docs/FP_CONTRACT_GGUF_QUANT_IQ3.md) ·
    [Quantize CLI](docs/CLI_QUANTIZE.md#12-rustymetal-quantize--hf---gguf-conversion--llama-quantize-identical-quantiser) ·
    [Quantiser notes](docs/QUANTIZE.md)
- Per-checkpoint Fast GPU calibration and unified profile store (`bin/cli/tune/{mod,calibration,runner}.rs`, `preflight/autotune/{fingerprint,calibrate,calibrate/schedule,profile_store,tune_profile}.rs`, `crates/policy/tests/policy.rs`):
  - Makes `rustymetal tune --model <PATH|NAME>` default to bounded Fast GPU per-checkpoint calibration cached at `$XDG_CACHE_HOME/rustymetal/profiles/<fingerprint>.json` (`UNIFIED_PROFILE_SCHEMA_VERSION = 1`, 4 MiB cap), resolving cache hits before loading weights, supporting `--recalibrate` and `--no-autotune` / `--no-tune-profile` zero-I/O bypass, and preserving the legacy A–B–A hill-climber (`tune_profile.json` v2 + `ledger.jsonl`) whenever legacy flags (`--out`, `--ledger`, `--steps`, `--long-ctx`, `--triplets`, `--seed`, `--ctx`, `--ctx-size`, `--profile`) are passed (refusing `--recalibrate` + legacy flags with exit `2`).
  - Adds `compute_checkpoint_fingerprint` (256-bit digest over schema version, `gpu_device_signature`, `rustymetal_git_sha`, bounded headers with a `64 MiB` GGUF cap, shard order/lengths, and two `4 KiB` `pread` samples of the outermost nonempty weight tensors), `UnifiedProfileStore` (ancestor-directory/symlink/`O_NOFOLLOW`/inode-checked atomic persistence + `apply_unified_profile_overrides`), `probe_schedules` (`60 ms` budget, up to 4 unique shapes per lever, `> 10%` separation across `t1_moe_mm_min_rows` for `1..=124` experts, `t1_gemm_min_m` at `M = 6` GGUF / `M = 8` dense, `t1_gemm_mm64_min_m`, and `t1_gguf_act_mm64_min_rows`), and 16-step host T0 `f64` KL KV calibration (`SealedTq4`, then `PhaseSmooth` at local `SPARSE_TOP_K = 1`; mean `<= 0.025` nats, max `<= 0.05` nats; zero model-family string literals enforced by `policy::no_model_names_in_kv_policy`).
    [Tune CLI](docs/CLI_REFERENCE.md#99-rustymetal-tune) ·
    [Serving tuning](docs/SERVE_TUNING.md#generating-a-tune-profile) ·
    [KV calibration contract](docs/fp-contract/kvcache.md#checkpoint-profile-kv-calibration)
- Wave 4 tiered sealed KV page spilling, Lagrangian dual LRU, and `X-RustyMetal-Kv-Spill` telemetry (`paged_dyadic_route_t1.metal`, `flash_decode_paged_sealed_tq4_t1.metal`, `kvcache/tq4/paged_sealed/{lru_dual,ops,seal_tx}.rs`, `kvcache/{pool,pool/attend,pool/batch,pool_alloc}.rs`, `nn/paged_forward.rs`, `serve/{spill_arena,paged/spill,paged,ctx_shift,metrics,config,http,openai,anthropic,responses,responses/store,encoder}.rs`, `examples/serve/{cli,main}.rs`):
  - Adds opt-in tiered spilling for Fast GPU sealed `--paged-kv` (`--kv-spill-dir DIR`, `--kv-gpu-pages N` [default `64`], `--kv-spill-kappa K` [default `2`], `--[no-]spill-deterministic` [default on], `--[no-]kv-spill-transcode-v2b` [default on]; router keys `kv_spill_dir`, `kv_gpu_pages`, `kv_spill_kappa`, `spill_deterministic`, `kv_spill_transcode_v2b`, with per-alias scoping and duplicate-dir refusal): keeps sketches, headers, forests, and sink/tail pages GPU-pinned while spilling evicted `(layer, page_id)` payloads to unwired host memory or `1 MiB`-aligned `F_NOCACHE` NVMe slabs tagged with `(page_id, generation_u32, v_width)` and shared `PagePinTable` COW pin guards.
  - Adds zero-re-rotation `SealedTq4 -> TqK4V2` V-plane down-tiering (`transcode_v4_to_v2`, `-22.22%` total / `-44.44%` V plane, gated on `!is_keqv_shared && v_width == CodeWidth::Four`) with per-layer `page_flags` (`PAGE_FLAG_V_WIDTH_2B`), scale-free Lagrangian dual LRU GPU routing (`LayerDualLru` / `SeqDualLru`, `Prim::PagedSealedAttention([u32; 17])`, 32-bit score search + 26-bit deferred cold-candidate search in `paged_dyadic_route_t1.metal`), and `0-ULP` deterministic step-barrier prefetch commits (pruning resident pages on truncate/release and rejecting stale/failed cold-fault commits).
  - Emits `X-RustyMetal-Kv-Spill: <reason>;mass=<f32>;churn=<u32>;top_k=<k>;total_blocks=<b_t>` (`kv_spill`, `ctx_shift`, `escalated_exact`, exposed via `Access-Control-Expose-Headers`) on `/v1/chat/completions`, `/v1/completions`, `/v1/messages`, and `/v1/responses`, exports 6 Prometheus series (`rustymetal:kv_spill_*` / router `rustymetal:model_kv_spill_*`), and adds `ResponseStore` lossless prompt+output `Vec<u32>` transcripts with opt-in `kv_spill_escalate_exact: true` on `/v1/responses`.
    [KV contract](docs/fp-contract/kvcache.md#tiered-sealed-page-spilling-lagrangian-dual-lru--v4-to-v2-down-tiering) ·
    [Serving reference](docs/SERVE_REFERENCE.md#overview--flags) ·
    [Router](docs/SERVE_ROUTER.md#--models-config-json) ·
    [Persistence](docs/SERVE_PERSISTENCE.md#context-shift---context-shift---keep-n-default-off)
- Sparse MoE Auto-Extents Slice 1b (`bin/cli/extent.rs`, `extent/{study,rmtc,rmstream,loss,trainer,trainer_io,exam,seal,receipt,forward}.rs`, `nn/{extent_forward,extent_gemma4}.rs`, `moe/{split,vjp}.rs`, `moe_store/{eval_node,prefill_bank,prefill_ring,prefill_worker}.rs`, `checkpoint.rs`, `grad.rs`, `crates/reference/src/kl.rs`):
  - Adds the `rustymetal extent` CLI (`init`, `cache-teacher`, `step`, `exam`, `seal`) with 1-line JSON `stdout` receipts (`schema: "rustymetal.extent/1"`, exits `0|10|20|30` with JSON and `1|2` on `stderr` only) for BF16 MoE Cores (`LFM2-8B-A1B`, `Gemma 4 26B-A4B`) strictly under `ExecMode::Exact` (T2).
  - Implements `RMTCACHE` v1 sparse top-64 + explicit-tail teacher caching (`compute_log_p_tail_t0`), chunked (`LOSS_CHUNK_ROWS = 128`) 65-way sparse KL (`kl65_loss_chunked` with flattened `TakeRows` VJP) + pre-`top-k` LEGO routing margin (`m = 0.5`, `λ_margin = 0.0625`) + LEGO anchor losses (`L_LM`, `L_match`, `L_router`), double-buffered `F_NOCACHE` `RMSTREAM` v1 `0..L_start` prefix streaming (`2 x 64 MiB` `Unpooled` `HostMem`), cold-extent `PrefillStagingRing` prefetch elision, T0 Core-drift exit-30 atomic rollback (`kl`, `ppl_rel`, `router_tv`, `router_jaccard`, advisory `router_js`, sharing `reference::kl::{ppl_from_mean_nll_t0, moe_router_drift_t0}` with `wsp::guards`), closed-book greedy recall exams, and local `ScatterAddRows` `imatrix` + atomic `.extent.gguf` sealing.
  - Extends autodiff and checkpointing with OOB-`NaN`-safe `SplitExperts` custom VJP, exact mixed-output `Prim::Matmul` / `Prim::GatherMatmul` VJP (`F16`/`BF16` -> `F32`), multi-output custom VJP groups (`grad::register_custom_vjp_multi` / `checkpoint::register_chunk_multi_with_leaves`), `grad::without_tracing`, and Nemotron-H / LFM2 activation checkpointing (`hidden_nemotron_h`).
    [Extent contract](docs/FP_CONTRACT_EXTENT.md) ·
    [CLI reference](docs/CLI_REFERENCE.md#910-rustymetal-extent) ·
    [Grad checkpoint contract](docs/FP_CONTRACT_GRAD_CHECKPOINT.md) ·
    [F32 residual contract](docs/FP_CONTRACT_GGUF_F32_RESIDUAL.md)
- Fast GPU sealed and dyadic sparse paged KV (`paged_dyadic_route_t1.metal`, `flash_decode_paged_sealed_tq4_t1.metal`, `flash_decode_dyadic_tq4_t1.metal`, `crates/metal/src/neon.rs`, `kvcache/tq4/paged_sealed/{mod,ops,dyadic_state,seal_tx}.rs`, `kvcache/{pool,pool/attend,pool/batch,pool_alloc}.rs`, `nn/paged_forward.rs`, `offload/cli/kv_load.rs`, `serve/{paged,config,loader}.rs`, `examples/serve/{cli,main}.rs`):
  - Extends `--paged-kv` (and router `"paged_kv"`) on Fast GPU to sealed KV (`tq4` resolving to `SealedTq4`, `tq-k4v2`, `tq-k3v2`) and opt-in dyadic sparse decode (`--kv-sparse-top-k N` / `"kv_sparse_top_k"`) across `D ∈ {64, 80, 128, 256, 512}` (`D = 80` padded to 128-channel codec storage with 3-word sketches) using a 16-row lossless sink, 64-token sealed pages, refcounted raw sinks/tails with exclusive-owner in-place appends, sealed-boundary radix prefix clamping (`reusable_prefix`), and direct fork/truncation refusal inside sealed pages (`ERR_REPLAY`), while Exact and CPU paging retain legacy 256-token `tq4`/`tq-k8v4`.
  - Adds `Prim::PagedSealedAttention`, `Prim::PagedDyadicHeader`, `Prim::PagedDyadicSign`, and `Prim::PagedDyadicFold` (with `t1_tq4_paged_sealed_{attend,sparse}` profiler labels, GPU/Fast-only CPU and autograd guards, `t1_tq4_sealed_merge_*` split-K merge reuse, cross-tile Walsh butterfly parity in `dyadic/routing.rs` and `flash_decode_dyadic_tq4_t1.metal`, and safe aarch64 NEON `xor_popcount` in `crates/metal/src/neon.rs`), plus explicit `--fast` CLI flag on `serve` and sealed sink/tail/forest budget accounting (`paged_slot_geometry`, `paged_raw_bytes`, `estimate_path_paged_kv_bytes`).
  - Registers all 51 `t1_tq4_paged_{dyadic,sealed}_*` kernels in `Domain::SealedTq4Fast` and audits them in `spillcheck` (plus standalone `spillcheck --paged-sealed`) for `0` register spills and `staticThreadgroupMemoryLength <= 16 KiB`.
    [KV contract](docs/fp-contract/kvcache.md#fast-sealed-page-routing-and-moments) ·
    [TQ4 contract](docs/FP_CONTRACT_TQ4.md#7-slice-3-cli--serve-wiring-mla-auto-bypass--draftmtp-isolation) ·
    [Serving reference](docs/SERVE_REFERENCE.md#overview--flags) ·
    [Router](docs/SERVE_ROUTER.md#--models-config-json)
- Classic absorbed MLA dyadic sparse KV decode extends `--kv-sparse-top-k N` and router `kv_sparse_top_k` to unquantised `512+64` latent caches on DeepSeek2 and unlooped GLM-5 without trained DSA indexers. It keeps 16 exact sinks, uses 64-row middle pages, and preserves the sparse budget across the MLA `tq4`/`tq-k8v4` bypass. DeepSeek V4.1 CSA2, looped two-bank GLM-5, trained DSA indexers, dynamic NTK RoPE on non-`mla_nope` layers, other latent geometries, and bidirectional encoders are refused.
  - `Prim::MlaDyadicSeal` builds GPU-resident page sketches and Welford moments incrementally. The four-input GPU `Prim::FastMlaAttention` overload routes by signed Walsh sketches in query-head tiles of 8 or 16 and reduces small retained page sets directly to limit cancellation. The CPU reference uses five inputs.
  - Cooperative server prefill and reasoning replay materialize page seals with the latent cache at each chunk boundary. Runtime estimates include the packed tree and coefficients. Persisted latent caches omit these derived buffers and rebuild them on demand.
  - `spillcheck` audits all 24 MLA pipelines for both Metal spill flags and the 16 KiB static threadgroup-memory cap on hardware with BF16 matrix support. Its decode pipeline list contains 978 entries, or 974 without `simdgroup_bf16`.
    [KV contract](docs/fp-contract/kvcache.md#classic-absorbed-mla-sparse-kv-t0-reference-and-t1-decode) ·
    [TQ4 contract](docs/FP_CONTRACT_TQ4.md#7-slice-3-cli--serve-wiring-mla-auto-bypass--draftmtp-isolation) ·
    [CLI reference](docs/CLI_REFERENCE.md#11-rustymetal-generate-cli-reference)
- Sparse MoE Auto-Extents Slice 1a (`extent/{mod,cli,format,mount,mount_io,staging,preflight}.rs`, `moe/split.rs`, `nn/moe_access.rs`, `preflight/extent.rs`, `serve/extent.rs`, `crates/metal/src/file_lock.rs`, `moe_store/{layout,decode_exec,eval_node,loader,prefill_worker}.rs`):
  - Adds GGUF v3 `.extent.gguf` (`adapter.type = "moe_extent"`, `schema_version = 1`, `alignment = 256`, allowlisted `blk.{L}.*.extent.*` tensors with finite F32 control tensors) and generation-numbered `.extent.open/` atomic staging (`rustymetal.extent.open/1`, advisory `.lock` `LOCK_EX|LOCK_NB` / `LOCK_SH|LOCK_NB`, `.partial` + `O_NOFOLLOW` + `fsync` + `rename`, APFS `clone_file_exclusive` rollback snapshots).
  - Adds 2-phase atomic fail-closed virtual MoE mounting (`--extent PATH`, `--extent-dir DIR`, `--mount-staging DIR` on `generate` and single-model `serve`) across sparse MoE decoders (`gemma4`, `lfm2moe`, `qwen4exp`, `deepseek2`, `glm5next`, `nemotron_h_moe`): statically collapses homogeneous resident formats into 1-launch MoE (`combine_experts_many`, `GgufWeight::try_concat_experts`), dispatches heterogeneous resident formats through deterministic zero-shader OOB-`NaN`-safe 2-bucket `Experts::Split(SplitExperts)` (`[E_tot, 4]` LUT + `u32::MAX` guard + `try_where`, refusing autograd VJP and DoRA base-weight norm), and mounts sealed `.extent.gguf` files onto Rung 2/3 offloaded MoE layers via `VirtualExpertSegment` (`O(1)` Core / `O(log M)` segments over `O_NOFOLLOW` `PreadFile`, refusing `--mount-staging` on offloaded MoE).
  - Adds `RLIMIT_NOFILE` preflight (`> 80%` warning, `> 100%` refusal), Metal router `maxBufferLength` and Stream #4 training memory estimators, Slice 1 CLI conflict checks (`exit 2` with `--adapter`/`--fuse-adapter`/`--lora*`/`--mtp > 0`/`--mtp-model`/`--models-config`/`-m ALIAS=PATH`, `--mount-staging` without `--slots 1`, and bidirectional encoders; disables auto-MTP), `GET /props` `"extents"` / `"staging_mounted"` reporting, and `;extents=<sha256_16>` KV persistence identity folding.
    [MoE contract](docs/fp-contract/moe.md#virtual-moe-extents--oob-nan-safe-2-bucket-splitexperts) ·
    [SSD offload contract](docs/FP_CONTRACT_SSD_OFFLOAD.md#65-virtual-moe-extent-segments-virtualexpertsegment) ·
    [CLI reference](docs/CLI_REFERENCE.md#11-rustymetal-generate-cli-reference) ·
    [Serving reference](docs/SERVE_REFERENCE.md#overview--flags)
- Zero-sync dual-bucket MoE `QMV <-> QMM` crossover and Phase 2 Apple M5 `W4A16` FP4/ternary `matmul2d` (`moe_route_partition_t1.metal`, `m5_fp4_mm_t1.metal`, `moe/crossover.rs`, `eval/fast_m5_moe.rs`):
  - Adds single-encoder deterministic GPU route partitioning (`t1_moe_route_partition_sram` for `E <= 512` in `18,500 B` static SRAM with 0 atomics and WAR-free `simd_shuffle` scan + `t1_moe_route_partition` device fallback for `E > 512`, `0` CPU readback) splitting bucketed Fast GGUF MoE experts into indirect tail QMV (`0 < m_exp < m_cross`) and heavy tiled QMM / M5 `matmul2d` (`m_exp >= m_cross`) buckets with `(0, 0, 0)` empty indirect grids, driven by static deterministic `m_cross` (`4` on Apple10 with M5 tensor ops active, `8` on Apple7..Apple9, or explicit `T1Thresholds::t1_moe_mm_min_rows`).
  - Extends lazy `Domain::FastM5Tensor` (`LanguageVersion::V4_0`, `MathMode::Safe`, `<= 8.5 KiB` static SRAM, unified `matmul2d` op, `0 B` extra epilogue SRAM, `ulong` pointer offsets) with 45 Phase-2 pipelines across `MXFP4`, `NVFP4`, `Q2_0`, `TQ1_0`, and `TQ2_0` for dense prefill (`M >= 16`, `t1_m5_fp4_mm32_*`) and dual-bucket heavy grouped MoE (`t1_m5_moe_fp4_mm32[_act]_*`, plain `32 × 64` and fused SwiGLU/GeGLU `32 × 32`), registered in `domains.rs` and `spillcheck.rs`.
    [MoE dual-bucket contract](docs/fp-contract/moe.md#zero-sync-dual-bucket-moe-qmv--qmm-crossover-and-m5-w4a16-heavy-bucket-t1-only) ·
    [FP contract](docs/FP_CONTRACT.md#dual-mode-execution-policy-execmodefast-vs-execmodeexact) ·
    [Quantization contract](docs/fp-contract/quant.md#t1-dense-gguf-mm64-and-fused-mm64_act-prefill)
- Cooperative step-boundary GPU yield, DPO auto ref-cache & 4-file resume, unified looped-span guards, `--loop-passes` clamping, in-training loop-depth trajectory gate, and stochastic early-pass auxiliary exit CE loss:
  - Adds `rustymetal::lora::yield_ctl` (`--yield-on-file PATH`, `--min-hold-secs N` default `300`, `exit 75` / `EX_TEMPFAIL`) across `lora-train`, `dpo-train`, and `full-train`, plus 4-file atomic checkpoint `--resume` / `--max-steps-this-run` / `--save-trainer-state` for `dpo-train` (`DpoTrainer::{save_checkpoint, from_checkpoint}`, `dpo_ref_meta.json`, `0-ULP` yield-resume parity).
  - Enables auto content-addressed DPO reference NLL caching by default on `--loss dpo` (`<out>/ref_nlls_<data_sha16>_<ref_sha16>.safetensors`, opt out via `--no-ref-cache`) and adds the fail-closed SFT->DPO anchor guard (`check_dpo_init_adapter_anchor`, requiring `--ref-from-init-adapter` or `--allow-base-ref` when combining `--init-adapter` with `--loss dpo`).
  - Adds unified cross-architecture looped-trunk metadata (`nn/loop_spans.rs`: `LoopedSpan`, `looped_header_from_path`, `precheck_loop_passes_path`, `LlamaModel::{looped_layer_spans, set_loop_passes}`) spanning Inkling-2, Nanbeige, and GLM 5.4 (`glm_loop`), wiring `--loop-passes N` (`1..=P`) across `generate`, `serve` (including `--models-config` `"loop_passes": N`, bidirectional encoder refusal, and `;loop_passes=N` KV persistence identity), and `wsp edit` (`--allow-looped-layer` preflight extended to GLM 5.4 looped cores).
  - Adds periodic Inkling-2 loop-depth trajectory evaluation in `lora-train` (`--loop-depth-eval-jsonl`, `--loop-depth-eval-every`, `--loop-depth-ref`, `--loop-depth-max-drift 0.025`, `--loop-depth-min-final-gain 0.38`, writing `loop_depth_history.jsonl` and atomic `loop_depth_abort.json`, reloading baseline on `--resume`) and stochastic early-pass auxiliary CE loss (`--loop-aux-exit-weight W` in `[0.0, 0.5]`, SplitMix64 `sample_aux_exit_pass`, `inkling2::forward_hidden_with_aux`, `checkpoint::hidden_nanbeige_with_aux`, `batch_nll_sum_with_aux`, `StepStats::{loss_main, loss_aux}`, `0-ULP` `ck = 0 == ck = 1` and `GPU == CPU`).
    [CLI reference](docs/CLI_REFERENCE.md#22-rustymetal-lora-train--rustymetal-dpo-train-cli-flags) ·
    [DPO contract](docs/FP_CONTRACT_DPO.md#4-reference-nll-cache---cache-ref-logprobs) ·
    [LoRA resume contract](docs/FP_CONTRACT_LORA_RESUME.md) ·
    [Inkling 2 contract](docs/FP_CONTRACT_INKLING2.md#10-stochastic-early-pass-auxiliary-exit-loss---loop-aux-exit-weight----loop-passes-clamping)
- Native `IQ3_S` (`file_type = 26`, `110 B / 256`) and `IQ3_XXS` (`file_type = 23`, `98 B / 256`, requires `--imatrix`) GGUF encoders (`reference::gguf_quant::{quantize_iq3_s, quantize_iq3_xxs}`, `crates/reference/src/gguf_quant/iq3.rs`, `gguf_quantize.rs`, `gguf_quantize/plan.rs`, `examples/quantize.rs`):
  - Adds deterministic host T0 encoders (plain and `--imatrix`-weighted) deriving D4-lattice neighbour tables directly from `IQ3XXS_GRID` (`K = 2` tiers) and `IQ3S_GRID` (`K = 3` tiers), byte-identical to Homebrew `llama.cpp` 1.2.0 / `ggml` 1.3.0 (`libggml-base.1.3.0.dylib`).
  - Exposes `--type iq3_s|iq3_s_pure|iq3_xxs|iq3_xxs_pure` and `--tensor-type ...=iq3_s|iq3_xxs` (`K % 256 != 0` falls back to `IQ4_NL` when `K % 32 == 0`, else `F16`), enforces the `IQ3_XXS` / `IQ3_XXS_pure` `--imatrix` requirement upfront in `PlanOverrides::validate_imatrix` (including `--ple-only` runs before opening the input), and promotes `AttnQ` and non-8-expert `AttnK` to `IQ2_S` (whole-file byte-identical to `llama-quantize IQ3_XXS`).
    [IQ3 encoder contract](docs/FP_CONTRACT_GGUF_QUANT_IQ3.md) ·
    [Quantize CLI](docs/CLI_QUANTIZE.md#12-rustymetal-quantize--hf---gguf-conversion--llama-quantize-identical-quantiser) ·
    [Quantiser notes](docs/QUANTIZE.md)
- Streaming sealed TQ4 prefill, Gemma 4 Fast shared-plane (`k_eq_v`) sealed KV, and dyadic sparse summary ablations (`flash_prefill_tq4_t1.metal`, `flash_decode_sealed_tq4_t1.metal`, `flash_decode_dyadic_tq4_t1.metal`, `kvcache/tq4/sealed/{keqv,ops}.rs`, `kvcache/tq4/persist.rs`, `kvcache/tq4/dyadic/{mod,attention,metal_ops}.rs`, `gemma4/kv.rs`, `examples/kv_quality.rs`):
  - Streams sealed prefill across the full output width in H64 tiles (`<= 16 KiB` prefill SRAM, down from `26 KiB`), adding 9 zero-SRAM / zero-spill `t1_tq4_sealed_qrot_d{128,256,512}_{f16,bf16,f32}` query-rotation pipelines (validated against `max_buffer_length`) and enforcing the T1 logical endpoint cap (`u32::MAX - 1024`) on Fast sealed attention.
  - Adds Gemma 4 Fast shared-plane sealed KV (`keqv::try_append`, `keqv::attend_donor`) for `k_eq_v` global layers under `KvQuant::SealedTq4` with H64-aligned proportional RoPE (`640` packed channels vs `1024` at `D=512, half=64`, folding `k_norm` into Q on shared unrotated channels), v3 persistence (`0x80` high bit on V width byte + `rotary_half`, aliasing packed planes on restore), and fail-closed refusals on Exact/CPU, independent append, vision spans (`ERR_VISION_NONCAUSAL`), and dyadic sparse decode/restore.
  - Adds `DyadicDeltaMode::{Off, DiagClamped, PhaseSmooth}` and `try_with_tau_mass` (finite positive `tau_mass`, default `0.01`) with `<= 3.1 KiB` dyadic attend SRAM (down from `3.5 KiB`), plus `kv_quality` flags `--exact`, `--decode-after <pos>`, `--kv-sparse-delta <off|diag|phase-smooth>`, `--kv-sparse-tau-mass <f32>`, and `--compare-exact`.
    [KV contract](docs/fp-contract/kvcache.md#sealed-block-h64-global-kv) ·
    [TQ4 contract](docs/FP_CONTRACT_TQ4.md) ·
    [Gemma 4 contract](docs/FP_CONTRACT_GEMMA4.md#23-per-layer-attention-k_eq_v-parameterless-v-norm-and-scale--10) ·
    [Persistence](docs/SERVE_PERSISTENCE.md#file-format-and-fingerprint)
- PyPI binary wheel packaging and OIDC Trusted Publishing CI (`pyproject.toml`, `.github/workflows/pypi.yml`):
  - Configures `maturin` (`maturin>=1.7,<2.0`, `bindings = "bin"`, `strip = true`, `locked = true`, `requires-python = ">=3.9"`) reading dynamic metadata from `crates/rustymetal/Cargo.toml` to package the `rustymetal` CLI binary for `uvx rustymetal`, `uv tool install rustymetal`, and `pip install rustymetal`.
  - Adds `.github/workflows/pypi.yml` building the `aarch64-apple-darwin` wheel on `macos-15` (`MACOSX_DEPLOYMENT_TARGET=14.0`, `PyO3/maturin-action@v1` with `sccache`) on `v*` tags and `workflow_dispatch`, and publishing `dist/*.whl` via `uv publish` (OIDC `environment: pypi`) on `v*` tag pushes.
    [Releasing](docs/RELEASING.md#pypi-binary-wheel-github-actions)
- Fast-tier paged KV attention (`--paged-kv` / router `paged_kv` on Fast GPU, Plan E Slice 3):
  - Adds dense Tier T1 paged full-causal attention (`Prim::FastKvAttentionPaged`, `Array::try_fast_kv_attention_paged`, `T1PagedAttnParams`, `eval/fast_attn_paged.rs`, `flash_decode_paged_t1.metal`, `flash_attn_paged_t1.metal`, `flash_attn_paged_wide_t1.metal` in `Domain::FastAttn`) with split-K decode (`Tq <= 15`, or `Tq == 16` when prefill grid `< 64` TGs; `128 MiB` / `max_buffer_length` partials cap, direct 1-dispatch output when `splits == 1`) and half-staged `simdgroup_matrix` prefill for `D ∈ {64, 128, 256, 512}` on Apple7+ GPUs (automatic T2 exact fallback on unsupported `D`, non-`simdgroup_f16_f32` devices, or threadgroup limits), `u32::MAX - 1024` logical endpoint guard, visible-only scalar fallback on non-finite Q/KV rows, and canonical quiet NaNs.
  - Adds Fast GPU paged `Tq4` / `TqK8V4` (`t1_tq4_flash_decode[_k8v4]_paged_*` with `ulong` `k_end` widening and `t1_store_exact` canonical quiet NaN reduce through `Tq <= 16`, plus 128 MiB-capped gathered decoded T1 flash prefill for `Tq >= 17`), boundary-Q8 (`Tq <= 15` packed Q8 decode + 128 MiB-capped decoded flash prefill for `Tq >= 16`), and the `128 MiB` (`KV_PREFILL_SCRATCH`) TQ4 prefill allowance in `PagedKvPool::bucketed_bytes` / `estimate_bucketed_bytes`.
  - Unlocks Fast GPU execution on `PagedKvPool`, `LlamaModel::forward_batch_tokens_paged`, and `serve --paged-kv` / router `paged_kv` (`--attn exact`), skips cached tune-profile `attn` overrides when `--paged-kv` is active (`serve/profile.rs`), and adds all 44 paged decode pipelines (20 dense + 24 TQ4) to `spillcheck` (954 decode pipelines total).
    [Serving reference](docs/SERVE_REFERENCE.md#overview--flags) ·
    [KV contract](docs/fp-contract/kvcache.md#fast-paged-dense-attention) ·
    [TQ4 contract](docs/FP_CONTRACT_TQ4.md#fast-paged-quantized-attention)
- `serve` `/v1/chat/completions` audio input (`input_audio` and `audio_url`, `stream: false | true`, single-model and multi-model router):
  - Adds `AudioParts` and `parse_messages_multimodal` (`serve/chat.rs`), `flatten_media_with_audio` and `apply_media` / `prepare_audio` / `splice_kind` (`serve/media.rs`), and `GenerationJob.audio` / `has_media` (`serve/engine.rs`, `serve/engine/admit.rs`, `serve/radix.rs`, `serve/batch_prefill.rs`, `serve/chat/reasoning_replay.rs`) supporting `qwen2.5o` 16 kHz WAV clips (up to 4 per request, `<= 30 s`, `<= 16 MiB`, `<= 1500` tokens/clip) alongside images in mixed text + image + audio turns.
  - Refuses audio without an audio projector (`400 NO_AUDIO_PROJECTOR` before base64 decode, including on `/v1/responses` and `/api/chat`), checks placeholder counts and header-only `plan` / `plan_audio` budgets against `ctx_size` strictly before pixel or PCM decode (including under `--context-shift`), skips disk KV persistence (`--slot-save-path`, `--cache-disk`) and turn-boundary reasoning rewind, and adds `mmproj::classify_and_validate_with_image_limits` refusing `--image-min-tokens` / `--image-max-tokens` when only an audio `--mmproj` is attached across `serve`, `generate`, `embed`, and `bench_omni_embed`.
    [Serving reference](docs/SERVE_REFERENCE.md#image-and-audio-input---mmproj) ·
    [Audio contract](docs/FP_CONTRACT_AUDIO_MULTIMODAL.md) ·
    [CLI reference](docs/CLI_REFERENCE.md#11-rustymetal-generate-cli-reference)

### Changed

- GGUF Q5_K weights use the file's verbatim 176-byte super-blocks. Eligible tensors map in
  place and streamed experts use Class 1 direct reads. Fast dense and MoE decode read the
  same layout, and Exact consumers retain their pinned output bits.
  [Quant layout](docs/QUANT_LAYOUT.md#q5_k) · [Mapped weights](docs/MAPPED_WEIGHTS.md) ·
  [SSD offload contract](docs/FP_CONTRACT_SSD_OFFLOAD.md#61-byte-identity--3-way-layout-classification-offloadweightformat)

- CPU default Exact attention and same-width Exact Flash attention parallelize eligible calls
  across complete query rows while preserving the serial output bits for each mode.
  [CPU attention contract](docs/fp-contract/attention.md#cpu-query-row-scheduling)

- Verbatim 1-bit GGUF `Q1_0` storage (`crates/reference/src/gguf.rs`, `crates/reference/src/gguf/{lowbit,repack}.rs`, `crates/kernels/src/msl/gguf_iq1.metal`, `crates/kernels/src/msl/fast/{gguf_lowbit_t1,gguf_deq_tile_t1}.metal`, `crates/rustymetal/src/gguf_quant.rs`):
  - Stores `Q1_0` verbatim as its original 18-byte blocks (`9` little-endian `u16` elements per 128 weights: `f16` scale `d` + 8 sign words, `1.125 bpw`, `-47.06%` vs the prior 34-byte 2-bit planar layout) in a `Dtype::F16` raw 16-bit bit-carrier (`GgufFormat::{interleaved,verbatim}` true, `qs_dtype() == Dtype::F16`, single buffer bound as both `QS` and `META`), enabling in-place `FileImage::u16_view` mapping and Class 1 SSD offload direct `pread` with aligned-copy fallback on `2 mod 4` expert-split offsets.
  - Specializes T2 `RxGgufQ1_0` (`RxQL`/`RxQRead` `ushort`/`packed_ushort2/4`) and T1 `T1GgufQ1_0` / `T1DeqTile<T1GgufQ1_0, 64u|32u>` (caching half `d` per 128-weight block, sign-bit select staging, zero register spills) while pinning `0-ULP` Exact consumer parity against the planar baseline hashes (`tests/quant_layouts/q10_layout.rs`, `crates/kernels/tests/t1_deq_tiles_spill.rs`).
    [Quant layout](docs/QUANT_LAYOUT.md#nvfp4-q1_0-q2_0-and-ptq1_0-layouts) ·
    [Mapped weights](docs/MAPPED_WEIGHTS.md) ·
    [Quantization contract](docs/fp-contract/quant.md#tile-staging-and-spill-evidence) ·
    [SSD offload contract](docs/FP_CONTRACT_SSD_OFFLOAD.md#61-byte-identity--3-way-layout-classification-offloadweightformat)
- Benchmark/example CLI hygiene, `> 4096` Exact prompt guards, shared `wsp` dispatch, and `kv_quality` multi-arm sweeps (`offload/cli/bench_guards.rs`, `src/bin/rustymetal.rs`, `src/bin/cli/bench.rs`, `examples/wsp/dispatch.rs`, `examples/kv_quality/{main,metrics,sweep,tests}.rs`, `examples/{bench_decode,bench_prefill,bench_long,bench_matrix,long_context,decode_logits,bench_attn_stages,bench_flash,bench_kv_attention,bench_mla,bench_muse_decode,flash_quality,qmm_quality}.rs`, `examples/eval_ppl/main.rs`, `examples/generate/cli.rs`):
  - Adds shared `offload::cli` helpers (`EXACT_LONG_PROMPT_LIMIT = 4096`, `check_exact_prompt_len`, vocab-safe `synthetic_prompt_tokens`, `kv_mode_label`), wiring `--allow-slow-exact` (refusing prompt lengths `> 4096` under `--exact`/`--t2`/`--cpu` or `long-context exact` with exit `2` unless overridden), upfront `kv_estimate` + `check_memory`, and `exec_mode`/`attn`/`kv` startup banners across `bench`, `bench-decode` (also adding `--chunk N` ahead of `BD_CHUNK`), `bench-prefill` (adding `--quant`/`--kv-quant`, `--kv-sparse-top-k`, `--[no-]kv-tq4-protect-boundaries`, `--kv-dtype default`, and strict flag validation), `bench-long` (strict unknown-flag exit `2` and `--flag=value` parsing), `bench_matrix` (adding `--quant`/`--kv-quant`, `--kv-sparse-top-k`, `--[no-]kv-tq4-protect-boundaries`), and `long-context`.
  - Unifies `wsp` subcommand dispatch in `examples/wsp/dispatch.rs` so both `rustymetal wsp` and `cargo run --example wsp` route `discover`, `cache-prelude` (`cache_prelude`), and `tune-loop` (`tune_loop`), lists all 12 `wsp` subcommands in `rustymetal --help`, and forwards extra subcommand args in `rustymetal help <cmd> [subcmd]` before `--help`.
  - Modularizes `examples/kv_quality.rs` into `examples/kv_quality/{main,metrics,sweep,tests}.rs`, adding repeatable Fast-mode `--arm <quant>[:sparse=<k>[:off|diag|phase-smooth]]` sweeps against a single cached unquantized baseline pass (`LazyStoredLogits` + `std::thread::scope` zero-allocation 2-pass `f64` KL/NLL scoring, `decision_p95_kl`, graceful `"status":"skipped"` for incompatible arms), `--attn exact|flash|auto`, `--t2`, chunked `ExactARunner` for `--compare-exact`, and `-h`/`--help` + strict arg validation across standalone examples (including explicit `<vocab_size>` / `--vocab N` on `decode_logits cmp` and `N >= 517` on `bench_kv_attention`).
    [CLI reference](docs/CLI_REFERENCE.md#52-benchmark--diagnostic-tools-rustymetal-subcommand--examples) ·
    [TQ4 contract](docs/FP_CONTRACT_TQ4.md#7-slice-3-cli--serve-wiring-mla-auto-bypass--draftmtp-isolation) ·
    [Eval contract](docs/FP_CONTRACT_EVAL.md#1-execution-mode--determinism-rule-eval-v1)

### Fixed

- Unquantised MLA KV caches now default to BF16 storage for F32 activations.
  Before this fix `mla_append` stored F32 latents behind the "keeping bf16" notice, doubling
  MLA KV memory (GLM-4.7-Flash at 32K: 4.24 GB to 2.25 GB) and bypassing the matrix gather.
  Slot and disk prompt-cache restores replay the saved tokens if storage resolves to BF16
  and a hydrated MLA store is F32. On append, F32 to BF16 is the only permitted change to
  an existing MLA store's dtype. The Mistral Small 4 HF parity test uses an explicit F32
  store. [KV dtype contract](docs/FP_CONTRACT_KV_DTYPE.md)
- A failed chunked forward on an MLA cache restores the original store, dtype and bits.
- Dyadic MLA merge skips the numerators of zero-weight splits and still propagates non-finite
  exact inputs and scores. Scalar gather retries an overflowing fold from finite inputs and
  scores in row order. A SIMD-group barrier in matrix gather orders value-multiply reads
  before the next tile overwrites its slab.
- The Fast Q8_0 bucketed MoE gate/up kernel avoids lane-register spills for F16 and BF16
  on the Apple M3 Ultra spillcheck baseline.
  [MoE contract](docs/fp-contract/moe.md#fast-gguf-decode-for-q5_k-and-q8_0)

- Multi-head Lagrangian dual-LRU recall, packed deferred scores, and step-barrier touch order (`crates/kernels/src/msl/fast/paged_dyadic_route_t1.metal`, `crates/rustymetal/src/kvcache/tq4/paged_sealed/lru_dual.rs`, `crates/rustymetal/src/serve/paged/spill.rs`):
  - Lowers `PI_MAX` from `16.0` to `3.5` (`lambda_max = 3.65 < 4.00 = max_safe_lambda(64)` via `max_safe_lambda(dim) = 0.5 * sqrt(dim)`), adds symmetric `DELTA_PI_MAX = 2.0` step-clamping on `next_pi` against uncapped physical cold-fault unions `M_union`, emits packed `def_out[at] = ((dim - best + 1u) << 16u) | (logical & 0xffffu)` scores in `paged_dyadic_route_t1.metal`, and adds multi-head vote-weighted `select_step_multihead` / fail-closed `decision_from_gpu(..., hkv, ...) -> Result<DualStepDecision>` ranking for `cold_faults` (capped to `gpu_pages`) and `deferred_prefetch`.
  - Starts and resets each layer at `DEFAULT_PI_INIT = 2.0`, clamped by the configured price maximum.
    Selected cold faults consume the deferred-read budget first, leaving
    `min(kappa, gpu_pages).saturating_sub(cold_faults.len())` deferred admissions.
  - Orders `commit_step_barrier` touches deterministically before `evict_excess()` — resident selected pages ascending by `(sel_votes, prior_lru_pos)`, committed `cold_faults` ascending by `(sel_votes, logical)`, and committed `deferred_prefetch` last at the MRU tail (`deferred_prefetch.iter().rev()` in deterministic mode) — preventing instant barrier eviction of deferred/cold needles and low-ID eviction bias (`tests/serve/kv_spill_recall.rs`).
    [KV contract](docs/fp-contract/kvcache.md#tiered-sealed-page-spilling-lagrangian-dual-lru--v4-to-v2-down-tiering)
- `extent compact` duplicate `--scores` layer ID rejection (`crates/rustymetal/src/extent/compact.rs`):
  - Fails closed in `parse_compact_scores_json` when `"layers"` contains duplicate numeric layer IDs (`extent compact: duplicate layer {layer} in scores JSON (key {k:?})`), with adversarial compaction boundary coverage in `tests/moe_suite/extent_s2b_compact_adversarial.rs`.
    [Extent contract](docs/FP_CONTRACT_EXTENT.md#7-rem-compaction-extent-compact-slice-2b)
- Paged KV spill descriptor bounds, batched GPU transfers, per-slot prefetch stream retirement, and graceful CLI slab drain (`examples/serve/cli.rs`, `kvcache/pool/attend.rs`, `kvcache/tq4/paged_sealed/{lru_dual,seal_tx}.rs`, `serve/{paged,paged/spill,paged/step,spill_arena}.rs`):
  - Bounds open NVMe spill slab descriptors (`MAX_OPEN_SLAB_FDS = 32`), reuses immutable spill records, batches sealed-page GPU extract/upload transfers (`extract_pages` / `upload_pages`), recycles per-slot routing buffers (`SpillRouteScratch`), and drains/unlinks slab files on graceful CLI interrupt shutdown (`with_interrupt_shutdown` / `serve_spilling_router`).
  - Retires in-flight paged spill prefetch independently per slot (`dispatch_slot_prefetch` / `await_slot_step_barrier` / `cancel_slot_prefetch`, preserving the unscoped arena watermark and closing staging before worker join) on request completion/cancellation, cached-sequence continuation/truncation, and prefill.
    [KV contract](docs/fp-contract/kvcache.md#tiered-sealed-page-spilling-lagrangian-dual-lru--v4-to-v2-down-tiering) ·
    [Serving reference](docs/SERVE_REFERENCE.md#overview--flags)
- Multi-model router disconnect watcher sharing (`serve/{engine,loader,router,router_serve}.rs`):
  - Passes the router's polled `DisconnectWatcher` via `SharedScheduler::new_with_watcher` into startup, preloaded, and dynamically loaded model schedulers so client disconnects cancel in-flight prefill and decode requests across all routed models.
- Contiguous dyadic TQ4 uniform register spills and `spillcheck` audit (`crates/kernels/src/msl/fast/flash_decode_dyadic_tq4_t1.metal`, `crates/kernels/src/bin/spillcheck.rs`, `crates/kernels/src/bin/spillcheck/reflection.rs`):
  - Binds immutable `RxDyadicAttn` and `RxDyadicRoute` parameters through `device const`, stages `RxDyadicAttn` and `pi_mask` in threadgroup memory, and hoists token-loop codec widths/scaling and route dimensions into locals so all 36 contiguous `t1_tq4_dyadic_*` pipelines in `Domain::SealedTq4Fast` compile with `kernelRegisterSpill = 0` and `kernelThreadInvariantRegisterSpill = 0`.
  - Adds all 36 contiguous dyadic pipelines (`contiguous_dyadic_kernel_names`) to `spillcheck` and `dyadic_spill_audit_has_zero_spills_and_fits_sram`, checking both register spill flags and `staticThreadgroupMemoryLength <= 16 KiB`.
    [KV contract (T1 Metal decode)](docs/fp-contract/kvcache.md#dyadic-welford-sparse-sealed-kv-t1-metal-decode)
- Auto Flash attention defaults, structural KV topology policy, `--slots auto` cap, and attention profiler (`kvcache/topology.rs`, `offload/cli/kv_load.rs`, `preflight/autotune.rs`, `serve/{profile,config,loader,slots}.rs`, `examples/serve/{args,cli,main}.rs`, `src/bin/cli/bench.rs`, `examples/{bench_decode,bench_prefill,bench_long,bench_matrix,long_context}.rs`, `eval/profile.rs`, `glm5/{model,loop_core}.rs`, `crates/policy/tests/policy.rs`):
  - Defaults `--attn` to `auto` (`exact|flash|auto`) across `serve` (single-model, multi-model router, and `--models-config` `"attn": "auto"`, clearing `ExplicitServeOverrides::ATTN` on last-flag-wins and guarding draft-model Flash inheritance in `load_draft`), `bench` (also applying matching `tune_profile.json` T1 thresholds in Fast mode via `T1ThresholdsGuard`, bypassed on `--no-tune-profile`/`--exact`/`--t2`/`--cpu` and dropped before `--eval`), `bench-decode`, `bench-prefill` (adding `--attn`), `bench-long`, `bench_matrix`, and `long-context` (also defaulting `--chunk` to `2048`): `auto` resolves to `AttnImpl::Flash` in `ExecMode::Fast` when supported (`supports_flash_attention`, explicitly excluding `deepseek41` and normalizing windowed `KvQuant::Auto`) and `AttnImpl::Exact` in `--exact`/`--t2`/`--cpu`/`--paged-kv` or on non-Flash models, while explicit `exact`/`flash` stays fail-closed.
  - Adds structural `KvModelTopology` / `GlobalKvBudget` (`kvcache/topology.rs`, zero model-family string literals enforced by `policy::no_model_names_in_kv_policy`, aligning `Glm5Config::physical_layer_for_slot` with `exec_schedule` and classifying `deepseek41` CSA2 as `LatentMla`): refuses explicit 2-bit value presets (`tq-k4v2`/`tq-k3v2`) when `!allows_v2b()` (`SharedKeQV`, `LatentMla`, or zero global independent-K/V layers), routes `--kv-quant auto` through `solve_auto_kv_conservative` (`none` / `SealedTq4` only, skipping 2-bit V) on narrow-bottleneck (`global_kv_heads <= 12` or `global_kv_dims <= 4,096`), shared-`K=V`, or trained-indexer topologies, and checks `allows_unsupervised_sparse` for non-MLA `--kv-sparse-top-k`.
  - Caps `--slots auto` at `MAX_AUTO_SLOTS = 16` (`serve/slots.rs`, aligned with `MAX_DECODE_BATCH`) and resolves contiguous KV policy before `--slots auto` sizing (`examples/serve/args.rs`, using silent pass-1 `resolve_kv_at_load_with_notice` so `--kv-quant auto` logs once).
  - Exposes `eval::profile::is_attention_kernel` matching all attention kernel-class profiler labels (Exact, Flash, Paged, SealedTq4, Dyadic, CSA2, QSA, RelSink, RadixTrunk, MLA) and wires it into `bench_long` and `long_context`.
    [CLI reference](docs/CLI_REFERENCE.md#11-rustymetal-generate-cli-reference) ·
    [Serving reference](docs/SERVE_REFERENCE.md#overview--flags) ·
    [Router](docs/SERVE_ROUTER.md#--models-config-json) ·
    [Serving tuning](docs/SERVE_TUNING.md#tier-t1-tune-profile) ·
    [KV contract](docs/fp-contract/kvcache.md#sealed-block-h64-global-kv) ·
    [TQ4 contract](docs/FP_CONTRACT_TQ4.md#7-slice-3-cli--serve-wiring-mla-auto-bypass--draftmtp-isolation)
- Fail closed on 1-D RoPE media (image and audio) caches under `serve --context-shift` (`kvcache/{mm,shift,persist,checkpoint,commit,rewind,shared_trunk}.rs`, `nn/model.rs`, `serve/{ctx_shift,openai,anthropic,ollama,responses}.rs`):
  - Tracks `first_media_pos: Option<usize>` across `KvCache` forwards, checkpoints, prefix snapshots, shared-trunk imports, and `TurnCheckpoint` / `ReplayAnchor` captures (`O(1)` cleanup in `mm_trim` when rewound to `len <= first_media_pos`), refusing both `KvCache::shift_context` and `KvCache::write_state` via `has_media_rows()`.
  - Rejects over-long media prompts before `fit_prompt` truncation (HTTP `400`, zero truncation stderr log), caps admitted media `max_new` to `ctx_size - prompt_len`, and skips media slots silently in `shift_full_slots` while keeping text-only shifting and `ExecMode::Exact` media prefill/decode unchanged.
    [KV persistence & context shift](docs/SERVE_PERSISTENCE.md#context-shift---context-shift---keep-n-default-off) ·
    [KV contract](docs/fp-contract/kvcache.md) ·
    [Audio contract](docs/FP_CONTRACT_AUDIO_MULTIMODAL.md)

## [0.5.2] - 2026-12-26

### Added

- `wsp edit` looped-core & forward-budget preflight guards and training `tok/s` progress units:
  - Refuses `--layer` targets inside looped recurrent cores (such as Inkling 2 `L6..L17` when `num_passes > 1`) before GPU probing unless `--allow-looped-layer` is explicitly set, reporting the unlooped coda span.
  - Unifies upfront `--budget` coverage warnings across both WSP edit paths before GPU probing, adds `--strict-budget` fail-closed exit, and fixes training throughput logs to report `tok/s` instead of `rows/s`.
    [WSP CLI](docs/CLI_WSP.md)
- NemoChonk Slice 3 — Pixtral `--mmproj`, SSD MoE pre-mixer `pread` overlap, and `TurnRewindRing`:
  - Unlocks `pixtral` vision projectors (`vision.rs`, `vision/pixtral.rs`) for `nemochonk` with
    upfront adjacent-pair (`traditional = true`) 2-D rotary validation (`validate_nemochonk_mmproj`),
    `v.token_embd.img_break` shape checks, optional paired `mm.1.bias`/`mm.2.bias`, and
    `qwen4::mm::{embed,model_tokens}` splicing in `nemochonk::{forward,mtp}`.
  - Adds `MoeArchKind::NemoChonk` 2-matrix (`up`/`down`, `UpDownOnly`) Shortcut-MoE scanning
    (`moe_store/gguf_scan.rs`, keeping inline `blk.{layers}` MTP resident and refusing
    `ffn_gate_exps.weight`), full NemoChonk budget deduction (`arch_kv_override`,
    `with_extra_scratch`, `prefill_staging_reserve` in `gguf/model.rs` / `moe_store/gguf_load.rs`),
    Rung 2 pre-mixer `pread` overlap (`should_overlap_decode`, `stage_decode_layer_overlap` ->
    `NemoChonkMoe::finish_routed` / `dispatch_arch::eval_prepared_span`, `0-ULP` Exact parity),
    and pinned `ArenaInUse` / `ShortPread` diagnostics (`moe_store/mod.rs`).
  - Wires `TurnRewindRing` (`kvcache/rewind.rs`) for NemoChonk GDP-3 recurrent state, folds
    NemoChonk GDP/DSA dimensions and per-block `is_gdp` schedule into `compute_arch_fingerprint`,
    and admits single-token 3D `[1, 1, d]` (`d > 0`) or 4D mHC `[1, 1, s, d]` (`s > 0 && d > 0`)
    `mtp_last_hc` tensors up to `32 KiB`.
    [NemoChonk contract](docs/FP_CONTRACT_NEMOCHONK.md#8-slice-3-pixtral-mmproj-ssd-moe-pre-mixer-overlap--turnrewindring) ·
    [SSD offload contract](docs/FP_CONTRACT_SSD_OFFLOAD.md#63-operation-order-side-tensor-orig_idx-chunking--prefill-double-buffering) ·
    [Vision notes](docs/VISION.md#53b-mistral-small-4--nemochonk-pixtral)
- Animated WebP frame decoding for multimodal embeddings and standalone images:
  - Adds RIFF/ANMF header validation, RFC 9649 §2.7.1 integer RGBA SrcOver compositing + disposal,
    and VP8L / raw or lossless VP8 `ALPH` plane decoding (`image/webp/anim.rs`, `image.rs`).
  - Composites frame zero for standalone `image::decode` (`--image`, chat `image_url`), streams
    ordered full-canvas RGB8 frames (up to 32 frames and `2^25` total canvas pixels) for
    `rustymetal embed --video-frames` and `/v1/embeddings` `video_frames` (`vision/media_frames.rs`),
    and enforces expanded frame/token budgets (and HTTP `413` encoder batch-work limits) before
    pixel or PCM decoding.
    [Vision notes](docs/VISION.md) ·
    [Serving reference](docs/SERVE_REFERENCE.md#multimodal-embeddings) ·
    [CLI reference](docs/CLI_REFERENCE.md#rustymetal-embed)
- Sealed KV speculative verification guards (`kvcache/tq4/sealed.rs`, `serve/{batch_step,spec,spec_sidecar,lora_set}.rs`, `nn/batch_decode.rs`):
  - Adds RAII `KvCache` helpers (`enter_sealed_verify`, `exit_sealed_verify`, `with_sealed_verify`,
    `try_with_sealed_verify_batch`, `max_sealed_verify_draft`), caps sealed speculative drafts to
    `<= 15` tokens (`1 + draft_len <= 16` rows, `SEALED_VERIFY_MAX_ROWS = TAIL_ROWS - SEAL_ROWS`),
    fast-paths unsealed batches, arms sealed-verify mode in `serve/batch_step.rs` and
    `serve/spec_sidecar.rs`, bypasses `forward_speculative_with_last_only` on non-speculative
    `last_only` sealed slots (both `B == 1` and multi-slot fallback), and scopes
    `group_capture_spec` per adapter group in `serve/lora_set.rs`.
    [KV contract](docs/fp-contract/kvcache.md#sealed-block-h64-global-kv) ·
    [TQ4 contract](docs/FP_CONTRACT_TQ4.md)
- Llama 4 (`llama4`) tiled vision projector (`--mmproj`):
  - Adds `vision/llama4.rs` (`ProjectorKind::Llama4`, `SUPPORTED_VISION_PROJECTORS` `"llama4"`),
    tiled canvas selection and bilinear RGB8 preprocessing with right/bottom zero-padding and
    multi-tile square thumbnails (`vision/preprocess.rs`, `PendingImage.thumbnail`), 2-D adjacent
    RoPE (`X + 1`, `Y + 1`, CLS at `0`), pre-LN bidirectional ViT blocks with erf GELU, pixel
    shuffle `(output_y, output_x, inner_y, inner_x, channel)`, bias-free `mlp.1 -> erf GELU ->
    mlp.2 -> erf GELU -> fc` F32 output, and standalone `VisionModel::encode_tiles`.
  - Attaches host separator embeddings (`<|tile_x_separator|>`, `<|tile_y_separator|>`, `<|image|>`)
    at `vision::attach`, splices media rows into `llama4` (`prepare_env` via `qwen4::mm::embed`,
    refusing `b > 1` multimodal forwards), disarms literal vision markers/separators with U+200B in
    chat templates (`vision::protect_llama4_markers`, `serve::chat::template::encode_body`), and
    validates activation metadata (`clip.use_silu=true` and QuickGELU `clip.use_gelu=false` without
    `clip.use_gelu_erf=true` refused in both `mmproj::inspect_header` and `vision/llama4::sizing`,
    explicit `clip.use_gelu_erf=true` accepted), oversized single tiles (`Error::Format`), manual
    sizing rules, and `--image-min-tokens` / `--image-max-tokens` limits.
    [Llama 4 contract](docs/FP_CONTRACT_LLAMA4.md#3-vision-projector-clipprojector_type--llama4) ·
    [Vision notes](docs/VISION.md#53c-llama-4-llama4)
- DeepSeek V4.1 (`deepseek41`) Tier T1 (`ExecMode::Fast`) CSA2 attention and hyper-connections:
  - Adds fused shared-KV CSA2 attention (`Prim::FastCsa2Attention`, `deepseek41/csa2_t1.rs`,
    `eval/fast_csa2.rs`, `csa2_attn_t1.metal`) grouping 8 query heads per shared K/V plane with
    separate raw/compressed operands, single-sink merge across split-K (targeting 256 threadgroups
    for `slots >= 32`, up to `min(slots / 16, 32)` splits, partial storage capped at `min(64 MiB,
    max_buffer_length)`, reduction pipeline resolved before encoding), and Exact fallback on CPU,
    missing `simdgroup_f16_f32`, mismatched KV dtypes, or head widths outside aligned `8..=512`.
  - Refactors shared fused mHC kernels into `rustymetal::mhc::fast` (`mhc_t1.metal`), reusing
    `Prim::FastMhcPreMix` and adding `Prim::FastMhcSinkhornPost { dsv4: true }` (`t1_mhc_dsv4_*`)
    for DSV4 row-softmax + epsilon, column-first Sinkhorn, and transposed residual updates while
    keeping token-isolated canonical NaN propagation and Exact F32 router accumulation.
  - Switches `deepseek41` projections and `logits_from_hidden` to mode-aware `effective_matmul()`
    while keeping `exact_logits_from_hidden` and T2 CPU/Metal parity bit-exact.
    [DeepSeek V4.1 contract](docs/FP_CONTRACT_DEEPSEEK41.md#tier-t1-execmodefast)
- T1 Metal kernels for GGUF `TQ1_0` and `TQ2_0`:
  - Adds `crates/kernels/src/msl/fast/gguf_tq_t1.metal` (`T1GgufTQ1_0` / `T1GgufTQ2_0`) sharing
    256-weight block-scale caching and SWAR `half4` staging across dense and MoE GEMM/QMV kernels
    (completing all 26 GGUF formats in `supports_t1_fused_gguf` and `spillcheck`: `1,007` GEMM and
    `910` decode pipelines).
  - Caps ternary bucketed gate/up QMV at `ROW_CHUNK = 2` (`moe_bucket_qmv_t1.metal`) to keep F32
    ternary pipelines at `kernelRegisterSpill == 0`.
    [FP contract](docs/FP_CONTRACT.md#gguf-quantisation-referencegguf--ggufmetal-gguf_iq1metal-gguf_iq2metal-gguf_iq2smetal-gguf_iq3metal-gguf_fp4metal) ·
    [Quantization contract](docs/fp-contract/quant.md#tile-staging-and-spill-evidence)
- `serve --paged-kv` Exact block-paged KV scheduler, CoW radix cache, and CLI/router wiring (Slice 2B):
  - Adds `serve/paged.rs` and `serve/paged/{batch,radix,step}.rs` driving prefill, ragged batched
    decode, and piggyback prefill strictly through `LlamaModel::forward_batch_tokens_paged`
    (`KV_BLOCK_SIZE = 256`, upfront deadlock-free pool `slots * ceil(ctx_size / 256)` blocks,
    budget preflight via `check_paged_pool_budget`, zero silent contiguous fallback).
  - Adds CoW `PagedRadixCache` (keyed by `(tokens, lora)`, late-binding before chunk 0, disabled
    for Dynamic NTK RoPE) and 2-tier deterministic LRU reclamation (`ensure_free_blocks_for_step`:
    radix entries by `(last_used, entry_id)`, then idle slots by `(last_used, slot.id)`), with
    HTTP `400` prompt-fit and `/v1/rerank` guards, slot-isolated HTTP `503` exhaustion,
    `POST /slots/{id}?action=erase` without `--slot-save-path`, `aux_lane` on idle foreground paged
    slots, `"paged_kv"` in `GET /props`, and router `paged_kv` config + bucketed memory sizing.
    [Serving reference](docs/SERVE_REFERENCE.md#overview--flags) ·
    [Serving router](docs/SERVE_ROUTER.md) ·
    [KV contract](docs/fp-contract/kvcache.md)
- `TQ1_0` and `TQ2_0` GGUF quantization encoders (`--type tq1_0|tq2_0`):
  - `reference::gguf_quant::{quantize_tq1_0, quantize_tq2_0}` (`lowbit.rs`),
    `rustymetal::gguf_quantize::QuantType::{TQ1_0, TQ2_0}` (`file_type` `36` / `37`,
    `54 B / 256` and `66 B / 256` with inline `f16` scale `d = max |x|`), `--tensor-type` /
    `--output-tensor-type` / `--token-embedding-type` overrides, and
    `doctor::gguf_file_type_name` (`36 => "TQ1_0"`, `37 => "TQ2_0"`).
  - Enforces `K > 0 && K % 256 == 0` pre-write on explicit `TQ1_0`/`TQ2_0` overrides while
    falling back to `F16` on unaligned rows under the default plan, promotes untied
    `output.weight` and tied `token_embd.weight` to `Q6_K` (`Q8_0` if `K % 256 != 0`), requires
    a weighted override when combined with `--imatrix`, and produces bit-identical repacked
    planes (`qs`, `meta`, `dequant_f32`, and `ExecMode::Exact` GPU/CPU matmul/forward) across
    `TQ1_0` and `TQ2_0`.
    [Quantize CLI](docs/CLI_QUANTIZE.md#12-rustymetal-quantize--hf---gguf-conversion--llama-quantize-identical-quantiser) ·
    [Quantization contract](docs/fp-contract/quant.md#tq1_0-and-tq2_0-gguf-encoding)
- Dyadic sealed KV split GQA attention tiles & per-KV-head block-moments dispatch:
  - `flash_decode_dyadic_tq4_t1.metal` and `kvcache/tq4/dyadic/metal_ops.rs` add 8
    `t1_tq4_dyadic_block_moments_d{64,128,256,512}_{f16,bf16}` pipelines (skipped on full
    selection, scratch checked against `max_buffer_length`) and split attend across shared GQA
    tiles (`tile ∈ {1, 2, 4}`, reusing `t1_tq4_sealed_merge_d{dim}_{dt}`), bringing all 36 dyadic
    pipelines to zero register spill with `<= 3.5 KiB` SRAM on the 16 attend pipelines (`<= 12 KiB`
    on the 12 routing pipelines).
  - Caches GPU node layout (`gpu_layout`), accounts for derived dyadic GPU buffers in
    `KvCache::add_unique_bytes`, drops pending routes on prefix snapshot/export/restore
    (`checkpoint.rs`, `shared_trunk.rs`), and adds `t1_tq4_dyadic_route` / `t1_tq4_dyadic_attend`
    profiler labels (`eval/profile.rs`).
    [KV contract (Metal decode)](docs/fp-contract/kvcache.md#dyadic-welford-sparse-sealed-kv-t1-metal-decode)
- NemoChonk external `--mtp-model` sidecar and CLI/serve/router integration:
  - Attaches a standalone single-block NemoChonk MTP GGUF (`--mtp-model PATH` on `generate` /
    `serve`; per-model `"mtp_model"` in `--models-config`, refused under `"defaults"`) via
    header-only pre-load validation (`nemochonk::mtp_sidecar::precheck_mtp_model`,
    `gguf::nemochonk_sidecar`), REAP-safe expert count resolution, and `from_sidecar` default
    `K = 3` preservation (`ExplicitServeOverrides::SPEC_K`, kept even on Rung 2/3 offloaded trunks).
  - Charges sidecar weight bytes plus `1.5 KiB/tok * ctx * slots` (`NEMO_MTP_KV_BYTES_PER_TOKEN =
    1536`) in router sizing, folds `+mtp:<file_identity>` into `persist.model_id`, and refuses
    dual inline+external MTP, `--no-mtp`/`--mtp 0`, `--adapter`/`--lora*`/`--fuse-adapter`,
    `--draft-model`, `--draft-head`, `--embeddings`, `rustymetal.draft_head` sidecars, encoders,
    and non-NemoChonk trunks fail-closed before loading trunk weights.
    [NemoChonk contract](docs/FP_CONTRACT_NEMOCHONK.md#51-inline-multi-token-prediction-mtp--blklayers) ·
    [CLI reference](docs/CLI_REFERENCE.md#11-rustymetal-generate-cli-reference) ·
    [Serving router](docs/SERVE_ROUTER.md)
- T1 Metal kernels for GGUF `IQ1_S` and `IQ1_M`:
  - `crates/kernels/src/msl/fast/gguf_iq1_t1.metal` enables dense and MoE Fast Metal GEMM and QMV
    pipelines for `IQ1_S` and `IQ1_M` (`24` T1 GGUF formats in `spillcheck`, `933` GEMM kernels),
    caps IQ1 bucketed gate/up QMV at 2 activation rows per pass (`moe_bucket_qmv_t1.metal`) for
    zero register spills, and guards dense T1 dispatch on `K % 32 == 0` and `simdgroup_f16_f32`
    (`eval/fast_quant.rs`, falling back to Exact on CPU or unsupported shapes).
    [FP contract](docs/FP_CONTRACT.md#gguf-quantisation-referencegguf--ggufmetal-gguf_iq1metal-gguf_iq2metal-gguf_iq2smetal-gguf_iq3metal-gguf_fp4metal)
- Paged KV `PagedBatchWriteTx`, paged forward bridge, and paged TQ4/load guards (Slice 2A):
  - Adds multi-sequence atomic CoW/tail `PagedBatchWriteTx` (`PagedKvPool::begin_batch_append`,
    `write_and_attend_layer`, `commit_with_roots`, `PagedSeqView`, `SlotQkv`) and the single-graph
    Exact-only `LlamaModel::forward_batch_tokens_paged` bridge for `Standard | MiniCpm5` (`0-ULP`
    vs contiguous in dense mode; `0-ULP` GPU == CPU in `Tq4` / `TqK8V4`).
  - Adds 16 KiB page-bucketed `PagedKvPool::bucketed_bytes` / `estimate_bucketed_bytes(_for_model)`,
    explicit-`ExecMode` `try_attention_layer(_batch)_with_mode` and paged TQ4 flash guards, full
    Llama 4 paged refusal (`"--paged-kv: Llama 4 decoder is not supported in paged serve yet"`), and
    `offload::cli::resolve_kv_at_load_for_paged` (retaining legacy `Tq4` / `TqK8V4` without
    upgrading to sealed KV while refusing `--kv-sparse-top-k` and unsupported quant modes).
    [KV contract](docs/fp-contract/kvcache.md) ·
    [TQ4 contract](docs/FP_CONTRACT_TQ4.md#7-slice-3-cli--serve-wiring-load-time-policy-mla-auto-bypass--draftmtp-isolation)
- Two-level `NVFP4` GGUF quantization (`--type nvfp4`):
  - `reference::gguf_quant::{nvfp4_slice_scale, encode_nvfp4_scaled}` and
    `rustymetal::gguf_quantize::nvfp4` stream two passes over dense 2-D and packed 3-D expert
    tensors (from GGUF or HF safetensors) to write positive F32 companion `<base>.scale` tensors
    (`S = max(ieee::div(amax, 2688), 2^-126)`, `1.0` for all-zero slices) alongside 36-byte
    64-weight NVFP4 blocks.
  - Falls back to F16 on unaligned `K % 64 != 0` under the default plan, enforces `K % 64 == 0` on
    explicit NVFP4 overrides, rejects companion-name collisions and loader-refused sites, and
    requires a weighted per-tensor override when combined with `--imatrix`.
    [Quantize CLI](docs/CLI_QUANTIZE.md#12-rustymetal-quantize--hf---gguf-conversion--llama-quantize-identical-quantiser) ·
    [Quantization contract](docs/fp-contract/quant.md#two-level-nvfp4-gguf-encoding)
- EuroBERT (`eurobert`) and Jina-BERT v2 (`jina-bert-v2`) Hugging Face → GGUF export:
  - Extends `hf_to_gguf` (`encoder.rs`, `encoder_tensors.rs`) to export EuroBERT (Pre-RMSNorm,
    full-head NeoX RoPE, default theta `250_000.0`, no scaling, no token-type table) and
    Jina-BERT v2 (ALiBi, fused GeGLU in `ffn_up`, unused `pooler.dense.*` omitted) with
    SentenceTransformers Dense projections and `0-ULP` Exact CPU/Metal round-trip parity.
    [Encoders contract](docs/FP_CONTRACT_ENCODERS.md#hugging-face-to-gguf-export) ·
    [Safetensors input](docs/QUANTIZE_SAFETENSORS.md)
- Sparse sealed KV Metal routing & functional GPU route buffers:
  - `flash_decode_dyadic_tq4_t1.metal` adds 12 zero-spill routing pipelines
    (`t1_tq4_dyadic_route_d{64,128,256,512}_{f16,bf16,f32}`, `<= 12 KiB` SRAM) alongside the 16
    attend pipelines (`<= 6,176 B` SRAM) and keeps attention accumulators in registers.
  - Carries per-head LRU route history in functional GPU buffers (`dyadic/route_ops.rs`,
    130-word header + ascending selected IDs, falling back to host reference routing when
    `128 < k < blocks`), shares immutable donor `gpu_sketches`, `gpu_moments`, and `gpu_rope`
    buffers across Gemma 4 consumers while preserving per-consumer route histories, rebuilds
    committed summaries in bounded batched slabs (`256` blocks / `20 MiB`) reusing key
    inverse-RoPE coefficients across KV heads, drops unevaluated pending routes before the next
    step, and preserves immutable GPU metadata across positive tail rewinds while resetting route
    history.
    [KV contract (Metal decode)](docs/fp-contract/kvcache.md#dyadic-welford-sparse-sealed-kv-t1-metal-decode) ·
    [KV contract (model forward)](docs/fp-contract/kvcache.md#model-forward-sparse-sealed-kv)
- DeepSeek V4.1 (`deepseek41`) Exact text decoder (Slice 1):
  - GGUF loader (`general.architecture = "deepseek41"`, 40 layers, `num_kv_heads == 1`,
    `head_dim <= 640`, `context <= 2^24`, `expert_gating_func == 4` `sqrtsoftplus`, grouped
    `attn_output_a` flattened or explicit 3-D layout, F32 router weight preservation, optional
    `deepseek41.ple.layers` Engram tables with `engram.token_map` / `pad_token_id`, dormant
    `exp_probs_b_vl.bias` validated and ignored with a `stderr` warning).
  - Bit-exact (`0-ULP` CPU == Metal) decoder using Exact graph operations (`logits_from_hidden`
    forces `MatmulImpl::Exact`): CSA2 compressed MQA (ratio 0/1/2 with pending odd-row buffering,
    trailing NeoX RoPE with unit-amplitude YaRN on compressed layers, inverse-rotated unitary
    VO-RoPE, indexer with `+1e30f` newest-block candidate pin, union softmax with per-head sinks),
    lagged multi-stream hyper-connections (`mhc::sinkhorn_knopp_dsv4` column-first Sinkhorn),
    Engram hash lookup + signed-sqrt sigmoid gate, and `moe::router_v4` (`sqrtsoftplus`, biased
    top-2 group selection, clamped SwiGLU).
  - Fail-closed Slice 1 boundaries: refuses multimodal GGUFs or tokens (`image_token_id`), SSD
    weight offload, `nextn_predict_layers > 0`, `pad_mask`, `--kv-window`/`--kv-quant`,
    `PagedKvPool`, `shrink_to`, `--context-shift`, KV persistence (`write_state`/`read_state`),
    turn rewind checkpoints (`capture_turn_checkpoint`/`restore_checkpoint_into_cache`),
    `truncate_stateless`, speculative verification (`--draft-model`), LoRA/IA³/full fine-tuning,
    WSP, residual steering/tapping, `excise_model`, `imatrix`, and `prune width-ridge`.
    [DeepSeek V4.1 contract](docs/FP_CONTRACT_DEEPSEEK41.md)
- Stored OpenAI Responses continuations, grammar mask cache, and tool-stream parity:
  - `POST /v1/responses` (`+ /v1/responses/input_tokens`) supports `previous_response_id` and
    `store` (default `true`) backed by a model-local bounded in-memory `ResponseStore` (`256`
    entries / `16 MiB` LRU, 128-bit random `resp_<32-hex>` capability IDs, weak Radix/rewind KV
    anchors with full transcript re-render fallback when evicted, and delta tokenization on eligible
    ChatML continuations); unknown/expired IDs return `404`.
  - Grammar caching adds a 16 MiB FIFO token-mask cache keyed by `(trie.id, grammar.id, state_id,
    vocab_limit)` (`<= 512` IDs sparse, else bitset), canonical JSON Schema keys (preserving
    `properties` order unless sorted), order-independent composed alternation keys, a request-level
    `WeakGrammar` tool grammar cache, and raises `--profile code` / `set_grammar_cache_cap` to `128`.
  - Tool-stream parity coalesces per-index tool deltas into one chunk entry on OpenAI
    `/v1/chat/completions` (keeping two-phase start + argument deltas on Anthropic and Responses),
    drops unclosed buffered calls on `length` truncation (`finish_on_length`), emits `15 s` SSE
    `: keep-alive\n\n` comments during quiet tool streaming, preserves prompt-end rewind
    checkpoints, and supports structural interleaved thought re-entry after completed tool calls
    (Qwen XML, GLM, DeepSeek, plus Gemma 4 special-token `<|channel>` re-entry) while keeping GLM
    special-token triggers and literal `<think>` prose parity.
    [Serving reference](docs/SERVE_REFERENCE.md#openai-responses-api) ·
    [Grammar contract](docs/FP_CONTRACT_GRAMMAR_MASK.md#4-vocabulary-byte-mapping-and-fail-closed-json-schema--gbnf-subset) ·
    [Tool calling](docs/SERVE_TOOLS.md)
- Sparse sealed KV CLI / serve wiring and GPU moments reuse:
  - `--kv-sparse-top-k N` (`--models-config` integer `"kv_sparse_top_k"`, `null` clears an
    inherited default) wired across `generate`, `serve`, `bench` (refuses `--share`, appends
    `+sparse(k=N)` to local KV label), `bench-decode`, `bench-long`, `long-context` (refused by
    `exact`), `eval-ppl` (requires `--prefill-chunk 1` and `-m`), and `kv_quality` (requires
    `--fast`), with single-model `serve` validating sealed KV support before draft loading and
    cache setup (preventing MLA auto-bypass).
  - `DyadicLayerState` caches the packed GPU forest moments buffer (`gpu_moments`, shared with
    Gemma consumers) and precomputed host RoPE pair prefix (`route_rope`) across non-seal tokens;
    `flash_decode_dyadic_tq4_t1.metal` skips Chan subtraction for untouched summary nodes
    (`taken == 0u`); `DyadicCache::for_model` validates RoPE frequencies upfront; and generic
    Q/K-norm attention skips Fast QKV fusion on sparse steps (`!cache.dyadic_step(t)`).
    [CLI reference](docs/CLI_REFERENCE.md#11-rustymetal-generate-cli-reference) ·
    [KV contract](docs/fp-contract/kvcache.md#dyadic-welford-sparse-sealed-kv-t1-metal-decode) ·
    [TQ4 contract](docs/FP_CONTRACT_TQ4.md#7-slice-3-cli--serve-wiring-load-time-policy-mla-auto-bypass--draftmtp-isolation)
- NemoChonk inline MTP (`blk.{layers}`), REAP-safe loader, 0-ULP speculative decode, and slot
  persistence (`NemoChonkMtpHead` / `NemoChonkMtpState`):
  - Loads optional inline `blk.{layers}` (`nextn_predict_layers in {0, 1}`, plain single-stream
    Sparse-MQA + 2-matrix MoE with zero `hc_*` and zero GDP state, default `NEMO_MTP_DEFAULT_K = 3`),
    derives REAP-safe MTP expert counts from `blk.{il}.ffn_up_exps.weight` cross-checked against
    `nemochonk.mtp.expert_count`, enforces fail-closed head/expert schedule checks, accounts for
    `+1.5 KiB/tok` KV+DSA in `adjust_kv_estimate` without double-counting trunk weights, and
    persists/validates section `"mtp_nemochonk"` in `slot_store` (`0-ULP` Exact parity with
    `gdp_with_steps` rollback).
    [NemoChonk contract](docs/FP_CONTRACT_NEMOCHONK.md#51-inline-multi-token-prediction-mtp--blklayers) ·
    [KV persistence](docs/SERVE_PERSISTENCE.md#file-format-and-fingerprint)
- Model-forward dyadic sparse sealed KV cache integration (`KvCacheConfig::dyadic_sparse`):
  routes eligible single-token global decode through the T1 sparse Metal kernel on `Standard`,
  `Qwen35Hybrid`, `MiniCpm5`, `Gemma4` (sharing donor moments/sketches with independent per-consumer
  route histories), and `MuseGlimmer` (NoPE global layers with post-sparse attention gating),
  keeps sealing boundaries lazy for buffer donation, keeps forest/route metadata derived from
  committed packed planes (absent from v3 persistence and `model_fingerprint`, invalidated on
  rollback/restore/reset/shared-prefix adoption, route-reset on positive tail rewind), and fails
  closed on Inkling 2, non-sealed caches, `ExecMode::Exact`/CPU, Dynamic NTK RoPE, multi-axis
  vision RoPE positions, and draft/MTP caches.
  [KV contract](docs/fp-contract/kvcache.md#model-forward-sparse-sealed-kv) ·
  [TQ4 contract](docs/FP_CONTRACT_TQ4.md#7-slice-3-cli--serve-wiring-load-time-policy-mla-auto-bypass--draftmtp-isolation)
- Looped Inkling 2 (`loop_cfg.num_passes > 1`) DPO/SimPO/ORPO sequential backward guard
  (`requires_sequential_backward`): selects the chosen-then-rejected reduction path even at
  `checkpoint_every = 0`, ensuring 0-ULP bit-identical loss, rewards, gradient norm, and updated
  adapter weights across `checkpoint_every in {0, 1, 2}` and `GPU == CPU`.
  [Gradient checkpointing contract](docs/FP_CONTRACT_GRAD_CHECKPOINT.md#4-sequential-dpo-pair-backward) ·
  [DPO contract](docs/FP_CONTRACT_DPO.md) ·
  [Inkling 2 contract](docs/FP_CONTRACT_INKLING2.md#6-looped-core-schedule-inkling2_loop-and-final-output-head)
- Multi-turn `serve` prompt-cache isolation, reasoning cache policy, and prefix-break diagnostics:
  - `--reasoning-cache-policy off|rehydrate|excise|auto` (default `auto`, router key
    `reasoning_cache_policy`): `auto` probes whether the active template preserves historical
    assistant reasoning (`rehydrate` caches up to 64 traces / `1 MiB` LRU and re-injects omitted
    traces; `excise` captures a pre-turn rewind anchor charged against `--rewind-budget-mib`,
    rewinds after generation, and replays only the clean visible turn into the slot and RAM Radix
    cache, falling back to `rehydrate` when historical rendering would rewrite earlier turns such
    as an active tool loop).
  - `--sort-tools` (router key `sort_tools`): canonicalizes tool parameter schemas (preserving
    `properties` order by default; sorting tool names and `properties` keys when enabled) and
    canonically sorts history `tool_calls` arguments.
  - Isolated auxiliary generation lane (`x-rustymetal-lane: aux` or non-streaming `### Task:` +
    `<chat_history>` heuristic with `max_tokens <= 256` and no `tools`): runs on a temporary
    `min(ctx_size, 4096)`-token scratch slot without prefix reuse or speculative drafting (`18 s`
    aging timeout -> HTTP 503).
  - Prefix-break classification (`none`, `system`, `tools`, `reasoning_stripped`, `history_edit`)
    via HTTP response header `x-rustymetal-prefix-break`, streamed `usage.prefix_break`, and
    Prometheus `rustymetal_prefix_breaks_total{reason="..."}`; Anthropic `/v1/messages` also
    reports `cache_creation_input_tokens`. Bidirectional encoders refuse `--reasoning-cache-policy`
    and `--sort-tools`.
    [Serving reference](docs/SERVE_REFERENCE.md#prompt-cache-isolation-reasoning-policy--diagnostics) ·
    [Router](docs/SERVE_ROUTER.md#--models-config-json)
- Dense float Qwen4 WSP, routed-expert-only LoRA, and Qwen4 activation checkpointing / in-memory
  merge:
  - `wsp` (`auto-deloop`, `edit`, `build-cov`, `unlearn`, `probe-depth`, `implant`, `apply-edits`)
    accepts dense float Qwen4 GGUFs with `--ple PATH` / `--offload auto|engram|none`, cacheless
    Exact probes (`wsp::probe_mlp_activations`, `wsp::probe_hidden_states`), routed-expert edits
    (`--targets routed-experts`), PLE damping with separate PLE identity checks (`W0Identity`
    `source_kind` / `ple_identity`), and in-memory JSON overlay replay (merged Qwen4 CoW GGUF
    export stays refused).
  - `lora-train` adds `--targets routed-experts` with optional `--experts SPEC` /
    `--expert-mask JSON` (persisted as `rustymetal_routed_experts` in `adapter_config.json`,
    refused by `dpo-train` / `DpoTrainer` and added to pre-load `CREATION_FLAGS`), `--ple` /
    `--offload`, Qwen4 cacheless Exact activation checkpointing (`hidden_qwen4`, `84.00 GiB` peak
    cap, `--preflight-only` Phase B including `peek_trainer_state_metadata` without requiring
    `optimizer_state.safetensors`), and boolean `--grad-checkpoint` enforcement.
  - `lora-merge` accepts dense float Qwen4 GGUFs (without `--out`, with optional `--ple` /
    `--offload`) for same-dtype in-memory merge validation (`--dtype` conversion refused).
    [WSP contract](docs/FP_CONTRACT_WSP.md#qwen4-dense-gguf-probes) ·
    [MoE LoRA contract](docs/FP_CONTRACT_MOE_LORA.md) ·
    [Merge contract](docs/FP_CONTRACT_LORA_MERGE.md#dense-qwen4-in-memory-merge) ·
    [Resume contract](docs/FP_CONTRACT_LORA_RESUME.md) ·
    [CLI reference](docs/CLI_REFERENCE.md#22-rustymetal-lora-train--rustymetal-dpo-train-cli-flags)
- Dyadic-Welford sparse sealed KV decode substrate: CPU T0 reference (`DyadicLayerState`,
  binary-carry block-count forest, symmetric sign sketches, LRU routing, phase-damped rotary
  summaries) and opt-in T1 Metal decode (`DyadicLayerState::try_decode_metal`,
  `flash_decode_dyadic_tq4_t1.metal` in `Domain::SealedTq4Fast`, up to 17 active summary nodes,
  zero register spills).
  [KV contract](docs/fp-contract/kvcache.md#dyadic-welford-sparse-sealed-kv-t0-reference)
- Factored half2 E2M1 Fast QMV for dense `MXFP4` and MoE `MXFP4`/`NVFP4` (`T1Fp4Qmv` in
  `gguf_fp4_t1.metal`, 4-byte `packed_uint2` loads, widen-before-multiply, double-edge E8M0
  scaling, zero register spills) and retuned mid-width (`4096 <= N < 65536`) dedicated `NVFP4`
  `qmv`/`qmv_add` dispatch to `(2, 2)`.
  [GGUF quantization contract](docs/fp-contract/quant.md#factored-half2-e2m1-fast-qmv-for-dense-mxfp4-and-moe-fp4) ·
  [Quant layout](docs/QUANT_LAYOUT.md)
- Python `ctypes` Inkling 2 loop-depth probe (`LlamaModel.inkling2_loop_depth_nlls(tokens, mask=None)`)
  and exported `rustymetal.Status` `IntEnum` mirroring `rx_status_t` (`0..=7`): wraps C11
  `rx_inkling2_loop_depth_nlls` with truthy `bool | int` mask conversion and single auto-grow retry up
  to `num_passes <= 1024`, while honoring `rx_model_exec_mode` in the decoder and keeping the output head
  on exact chunked F32 projection.
  [C ABI](docs/capi.md#inkling-2-loop-depth-probe)
- Apple M5 Metal 4.0 T1 tensor-ops GEMM backend (`Domain::FastM5Tensor`,
  `m5_dense_matmul_t1.metal`, `m5_gguf_mm_t1.metal`, `CompileOptions::metal4_t1()`, archive
  tag `|v4.0-m5-tensor-t1-s8|`): lazy `mpp::tensor_ops::matmul2d` (`64 × 64`, `f32`
  accumulation, `relaxed_precision = false`, `MathMode::Safe`) for `ExecMode::Fast` dense
  (`t1_m5_dense_mm64_{nn,nt}_{f16,bf16,f32,f16_f32,bf16_f32}`) and GGUF
  (`t1_m5_gguf_mm64_{q4_0,q4_k,q5_k,q6_k,q8_0}_{f16,bf16,f32}`) prefill GEMMs. Opportunistically
  enabled on `GpuFamily::Apple10 && GpuFamily::Metal4` with process-wide fallback latch on
  pipeline error, `RUSTYMETAL_NO_M5_TENSOR=1` > `RUSTYMETAL_FORCE_M5_TENSOR=1` precedence, and
  mechanical isolation from `ExecMode::Exact` (T2).
  [FP contract](docs/FP_CONTRACT.md#dual-mode-execution-policy-execmodefast-vs-execmodeexact)
- Accelerated NVFP4 Fast matvec decode (`gguf_nvfp4_t1.metal`): decodes packed E2M1 nibble
  pairs into `half2` values scaled by 2^-15 and applies `ftz(ue4m3(d) * row_scale_2) * 32768.0f`
  after each 16-weight activation dot in safe math (preserving IEEE `0.0 * NaN` and zero register
  spills across all 21 NVFP4 pipelines).
  [GGUF quantization contract](docs/fp-contract/quant.md#dedicated-q8_0-and-nvfp4-fast-matvecs)
- Inkling 2 Loop cacheless eval-only per-depth NLL probe
  (`rustymetal::nn::inkling2_loop_depth_nlls`, C11 `rx_inkling2_loop_depth_nlls`): runs the
  prelude once and evaluates chunked exact F32 mean next-token NLL across every loop exit
  `k = 1..=num_passes`, respecting active LoRA adapters and in-place WSP edits while forcing
  LoRA dropout off via RAII `lora::dropout_eval_guard()`.
  [Inkling 2 contract](docs/FP_CONTRACT_INKLING2.md#9-cacheless-eval-only-per-depth-loop-exit-nll-probe-inkling2_loop_depth_nlls) ·
  [LoRA dropout contract](docs/FP_CONTRACT_LORA_DROPOUT.md) ·
  [C ABI](docs/capi.md#inkling-2-loop-depth-probe)
- Long-context code KV canary (`scripts/eval_kv_code_canary.py`, pure Python 3 stdlib:
  `--dry-run` self-test and live `16K–64K` symbol-dense code Q&A, paired `2x2` logic flips,
  RULER VT/CWE, and 3-hop trace quads over `none` / `tq4` / `tq-k4v2` / `tq-k3v2`) plus
  `examples/kv_quality.rs` `--decision-tokens` (`pos >= 1024` decision vs bulk-syntax KL and
  argmax agreement), `--json` reporting, and strict CLI argument validation.
  [Diagnostic tools](docs/CLI_REFERENCE.md#52-benchmark--diagnostic-tools-rustymetal-subcommand--examples)
- Low-rank Trace-Gram delta norm telemetry (`max_frob`, `rms_frob`, `clamped`) and
  optional symmetric clamping (`--max-lora-frob X`, `--max-lora-frob-mode abs|rms`) on
  `lora-train` and `dpo-train` (`LoraTrainer` / `DpoTrainer` `with_delta_norm_clamp`,
  `DeltaNormClamp`, `DeltaNormMode`). Resolves ambiguous, range-limited, or cancelling
  slices on the host via F64 Householder thin QR and Shewchuk exact dot expansions without
  materializing dense deltas, refuses clamps with IA³ adapters, and aborts before commit on
  non-finite norms or uncertified clamps.
  [Delta norm contract](docs/FP_CONTRACT_DORA.md#4-low-rank-delta-norm-and-symmetric-clamp) ·
  [CLI flags](docs/CLI_REFERENCE.md#22-rustymetal-lora-train--rustymetal-dpo-train-cli-flags)
- NemoChonk REAP calibration (`prune reap-collect`) and raw-byte trunk slicing
  (`prune reap-slice`) for GGUF and HF Safetensors: taps latent trunk experts while
  preserving inline MTP blocks verbatim, slices NemoChonk HF router/scale companions,
  validates preserved MTP router/expert counts against `nemochonk.mtp.expert_count`, and
  records `nemochonk.mtp.expert_count` on output. Direct GGUF and HF quantization
  (`DiskGguf`, `HfSource` / `NemoChonkSource`) now streams 3-D expert tensors in bounded
  row slabs while preserving per-expert imatrix weights, and low-occupancy Fast QSA decode
  (`base_tgs <= 4`) raises the split-K ceiling to 64 splits (`min_keys = 16`).
  [Prune contract](docs/FP_CONTRACT_PRUNE.md) ·
  [NemoChonk contract](docs/FP_CONTRACT_NEMOCHONK.md) ·
  [Quantization contract](docs/FP_CONTRACT_GGUF_QUANT_EXT.md)
- Sealed Block-H64 global KV (`--kv-quant auto|tq4|tq-k4v2|tq-k3v2`) and load-time KV quantisation policy (`solve_auto_kv`, `resolve_kv_at_load`). Eligible models (`Standard`, `Qwen35Hybrid`, `MiniCpm5`, `Gemma4`, `MuseGlimmer`, `Inkling2`) keep 16 lossless 16-bit sink rows, irrevocable 64-token mean-centered/H64-rotated sealed blocks (`K4V4`, `K4V2`, `K3V2`), and an 80-row 16-bit live tail (supporting up to 16 speculative verify rows without sealing draft rows) on global layers while keeping model-defined SWA rings lossless 16-bit. Includes T2 `kv_sealed_tq4.metal` (0-ULP GPU == CPU), T1 `flash_decode_sealed_tq4_t1.metal` / `flash_prefill_tq4_t1.metal` (`Domain::SealedTq4Fast`), Muse gated sealed decode, Inkling 2 relative-bias zero-sink sealed attention, and version-3 KV state persistence (`v3;` + `;tq4_schema=sealed_bms_h64_v1`, tag `3` sealed planes, v3 SWA rejected-row scrubbing, and per-slot geometry validation). [KV contract](docs/fp-contract/kvcache.md#sealed-block-h64-global-kv) · [TQ4 contract](docs/FP_CONTRACT_TQ4.md) · [CLI reference](docs/CLI_REFERENCE.md#11-rustymetal-generate-cli-reference) · [Persistence](docs/SERVE_PERSISTENCE.md#file-format-and-fingerprint)

- Target-conditioned sidecar speculative drafting and distillation (`rustymetal draft-train`
  with `--quant-out q8_0|q4_k|bf16`, optional RMVF shortlist, and `--adapter` / `--wsp-patch`;
  `generate` / `serve` `--draft-head PATH`, auto-detection via `--draft-model`, `--spec-max-ctx`,
  and router `draft_head` / `spec_max_ctx` / `spec_max_slots`). Supports Inkling 2 shortconv
  speculative rollback, additive `--lora` composition alongside `wsp-lowrank-edit-v1` when a
  sidecar is active, bounded top-K KL + Smooth-L1 distillation with dense output-head dtype
  narrowing, and refusal of Hadamard-folded sidecar GGUFs.
  [Draft-train CLI](docs/CLI_REFERENCE.md#24-rustymetal-draft-train) ·
  [Serving reference](docs/SERVE_REFERENCE.md#speculative-decoding) ·
  [Sidecar contract](docs/FP_CONTRACT_SAMPLING_EXT.md#6-sidecar-draft-heads) ·
  [F32 residual contract](docs/FP_CONTRACT_GGUF_F32_RESIDUAL.md#3-scope-inference-only-fail-closed-training--merge)

- `dpo-train --cache-ref-logprobs FILE` stores one F32 reference NLL pair per
  preference example and skips reference forwards during training. The reference
  defaults to the frozen base. `--ref-from-init-adapter` uses the frozen SFT
  adapter, and cached warm-starts load the same snapshot used to key the cache.
  Both cache modes reject scheduled Dynamic NTK micro-batches whose unequal
  widths can change reference scoring. Use `--rewrite-ref-logprobs` to replace a
  stale cache. [DPO cache contract](docs/FP_CONTRACT_DPO.md#4-reference-nll-cache---cache-ref-logprobs)

- `wsp tune-loop` evaluates GLM Loop, coda and MTP gains from a cached Exact prelude.
  It writes the candidate scores and can publish a checkpoint patched with the
  winning gains. [WSP CLI](docs/CLI_WSP.md#9-cli-rustymetal-wsp-tune-loop)

## [0.5.1] - 2026-12-25

### Added

- `prune fold-gates` folds pre-output attention gates on Muse-Glimmer and MiniCPM5 GGUFs and Qwen3.5 HF Safetensors under Exact per-layer and cumulative KL limits. [Prune CLI](docs/CLI_REFERENCE.md#85-rustymetal-prune-fold-gates)
- `serve --wsp-patch` mounts `wsp-lowrank-edit-v1` on GLM-5 GGUF and HF Safetensors, including live MTP projection targets. Region gains are configurable and part of the KV namespace. [Serving reference](docs/SERVE_REFERENCE.md#weight-space-patches)

- Gemma 4, Muse Glimmer, and Inkling 2 bound local KV storage with per-slot sliding-window rings. Version-1 cache files preserve the ring geometry and cursor, and restore accepts older flat K/V files. [KV contract](docs/fp-contract/kvcache.md#model-defined-swa-rings)
- Fast speculative verify widens dense multi-query flash decode to 2–15 rows, packed Q8 split-K to 15 rows, and contiguous TurboQuant decode to 16 rows. [Flash dispatch](docs/FP_CONTRACT.md#dual-mode-execution-policy-execmodefast-vs-execmodeexact)
- MiniCPM5, looped Nanbeige, and gpt-oss support LoRA, DoRA and IA³. Adapter activation checkpointing covers those models and Llama 4. [Adapter contract](docs/fp-contract/lora.md#architecture-specific-adapter-behavior)
- `bench_gguf_mm` can force the bench-only GGUF `mm64x32` prefill kernel. [Kernel contract](docs/fp-contract/quant.md#benchmark-only-t1-gguf-mm64x32-prefill)
- GGUF quantisation rejects strictly negative derived importance weights. Imatrix writers reject strictly negative squared sums. [Imatrix contract](docs/FP_CONTRACT_IMATRIX.md#4-gguf-tensor-naming--qwen35-value-head-tiling)
- Looped Nanbeige scales learning rates for reused parameters and runs sequential preference backward at every checkpoint interval. [Nanbeige contract](docs/FP_CONTRACT_NANBEIGE.md)
- Fast flash prefill specializes head dimension 72 with 32-query by 16-key tiles.
  Empty bidirectional key sequences use Exact attention and return positive zero.
  [Attention contract](docs/fp-contract/attention.md#fast-flash-prefill-at-d--72)
- DSA-marked `deepseek2` GGUFs load through GLM-5, with validation for indexer
  geometry and share-group producers. The MoE offload schedule follows `glm_loop`
  cycles. [GLM-5 contract](docs/FP_CONTRACT_GLM5.md) · [Offload contract](docs/FP_CONTRACT_SSD_OFFLOAD.md)

- Schema-v2 tune profiles key Fast settings by checkpoint topology, draft inventory, requested profile, and host and build. Router admission carries the resolved entry into the load and binds T1 thresholds per model. Fast `generate` can use compatible cached settings. [Serving tuning](docs/SERVE_TUNING.md#tier-t1-tune-profile)
- Nemotron-H and LFM2 gain Exact WSP probes and read-only residual taps, transactional float readout editing, and CoW GGUF export. LFM2 allows opt-in edits of eligible resident float expert downs. [WSP contract](docs/FP_CONTRACT_WSP.md#51-nemotron-h-and-lfm2-exact-probes-and-residual-taps)
- Fast GGUF prefill includes the 64-tile split-K boundary. The `bench_gguf_mm` example adds explicit kernel selection and a Qwen3 Q4_0 down-projection fixture. [GGUF schedules](docs/PERFORMANCE_NOTES.md)
- WSP adds Exact MLA/DSA and KDA readout probes, transactional float projection edits, and checkpoint writeback for DeepSeek2, non-looped GLM-5, and KimiLinear. GLM-5 mHC refuses directional edits and MGS. [WSP contract](docs/FP_CONTRACT_WSP.md#24-exact-mla-and-kda-readout-probes)
- Causal multimodal embeddings require explicit model position limits. The CLI refuses absent or zero limits before media file reads. BERT multimodal forward rejects zero limits and checks expanded positions before splicing. The WAV reader requires odd-sized chunks to have their pad inside RIFF. [Multimodal contract](docs/FP_CONTRACT_AUDIO_MULTIMODAL.md)
- LoRA, DPO, and full-model training refuse to commit updates with non-finite loss or gradient norm. [Trainer commit checks](docs/FP_CONTRACT_GRAD_CHECKPOINT.md#trainer-commit-checks)
- Rust `EncoderEditSession` supports Exact probes, float projection edits, raw-bit rollback, and single-file GGUF export for EmbeddingGemma and T5. BERT-family encoders are refused. [Encoder WSP](docs/CLI_WSP.md#embeddinggemma-and-t5-encoder-edits-in-rust)
- `generate` accepts `-m PATH` and `--model PATH` as alternatives to the positional model. [Generate CLI](docs/CLI_REFERENCE.md#11-rustymetal-generate-cli-reference)
- Gemma 4 E2B/E4B Exact text probes cover PLE and shared KV. WSP supports PLE row overlays and eligible non-directional edits. [Gemma 4 WSP contract](docs/FP_CONTRACT_WSP.md#8-weighteditsession-editops--t0-locators)
- `wsp build-cov` builds per-physical-layer MoE covariance for Inkling 2 and Inkling 2 Loop with float expert down weights. [WSP CLI](docs/CLI_WSP.md#build-a-covariance-cache)
- Hugging Face MoE loading accepts singular or plural shared-expert tensor stems per layer, with matching names in WSP reports and session state. [MoE contract](docs/fp-contract/moe.md)

- `embed` and `POST /v1/embeddings` accept images and ordered video frame images on supported models with an attached vision projector. [Embedding CLI](docs/CLI_REFERENCE.md#rustymetal-embed)
- A compatible `qwen2.5o` Whisper projector enables 16 kHz WAV input in `embed --audio`, `generate --audio`, and `POST /v1/embeddings`. Vision and audio share a projector-output cache. [Multimodal embeddings](docs/SERVE_REFERENCE.md#multimodal-embeddings)
- `wsp discover` streams GLM-5.4 Safetensors checkpoints in Exact mode and writes `wsp-lowrank-edit-v1` factors from two prompt cohorts. [WSP CLI](docs/CLI_WSP.md#8-cli-rustymetal-wsp-discover)

- `rustymetal tune` explicitly measures bounded Fast T1 dispatch and eligible serving knobs. It uses matched A–B–A triplets, including six-token GGUF prefill, and writes a tune profile and candidate ledger. [Tune CLI](docs/CLI_REFERENCE.md#99-rustymetal-tune)
- `wsp edit --contrastive-pairs` accepts plain-text JSONL and derives paired spans by comparing the full token sequences. It loads bundled protect anchors by default unless an explicit protect file or `--no-default-protect-spans` is supplied. [WSP CLI](docs/CLI_WSP.md#plain-text-pair-input)
- Qwen3.5 WSP supports Exact Gated DeltaNet readout taps and Rust `LinearAttnOut` column edits, with JSON replay and float checkpoint writeback. CoW GGUF checkpoint export restores the on-disk `ssm_out` head order. Portable export from a GGUF base refuses readout JSON ops, and `wsp verify-quant` refuses readout targets. [WSP CLI](docs/CLI_WSP.md#qwen35-linear-attention-readout)
- `wsp cache-prelude` streams Exact-mode layers from supported HF safetensors directories through a two-slot ring, without mapping weights, and writes a `wsp-prelude-v1` activation file. [WSP CLI](docs/CLI_WSP.md#7-cli-rustymetal-wsp-cache-prelude)
- WSP mutation refuses file-mapped storage across supported architectures. C11/Python session creation and restoration detach mapped float targets. Live C11/Python sessions can opt in to routed-expert column edits, and supported CLI entry points accept `--allow-routed-experts` for JSON replay. Router config supports `wsp_allow_routed_experts`. [WSP contract](docs/FP_CONTRACT_WSP.md#84-editop-rounding-special-value-rules--rollback-wspops-wspsession-wspmutate)
- `serve` uses a per-request MTP depth controller in single-slot and batched decode, with caps for context length and live concurrency. `--pruned-draft-head` optionally loads an RMVF table to narrow eligible greedy draft projections. Target verification keeps the full vocabulary. [Serving reference](docs/SERVE_REFERENCE.md#speculative-decoding)
- `wsp edit` checks candidates against step and stock-model baselines. Multi-group `--kv-axioms` captures stock baselines before the first edit and refreshes step baselines after an accepted group if another group remains. `--max-cum-kl` sets the stock KL ceiling, and `edits.json` reports cumulative guard metrics. [WSP CLI](docs/CLI_WSP.md#step-and-cumulative-acceptance-guards)
- Single-model Fast decoder serving accepts a matching `tune_profile.json` with bounded T1 thresholds. `serve`, `generate`, and `bench` accept `--no-tune-profile` to select static thresholds. `preflight::autotune` adds a header-only model inventory and static serving-size solver. [Serving tuning](docs/SERVE_TUNING.md#tier-t1-tune-profile)
- Fast GPU attention fuses Q/K RMSNorm, RoPE, and the head transpose on eligible layers at sequence lengths of at least two. Gemma 4 also fuses unit V RMSNorm on non-shared layers and uses a Q-only variant on shared-KV layers. [Attention contract](docs/fp-contract/attention.md#fast-qkv-rmsnorm-rope-and-transpose)
- Q8_0 and NVFP4 have dedicated Fast matvec, residual add, and gated activation kernels. NVFP4 stores packed per-block scale bytes with one F32 scale per row. Q8_0 applies block scales before activation dots, while NVFP4 decodes 2^-15-scaled `half2` E2M1 pairs and restores `ftz(ue4m3(d) * row_scale_2) * 32768.0f` after each 16-weight dot in safe math. [GGUF quantization contract](docs/fp-contract/quant.md#dedicated-q8_0-and-nvfp4-fast-matvecs)
- `wsp apply-edits` accepts saved sessions and low-rank `edit.safetensors` bundles. For HF bundles, it patches eligible MXFP8, FP8 or native float targets without GPU initialization and can emit only dirty shards plus a manifest. It publishes the staged shards and sidecars in one directory rename. `wsp export` writes PEFT, GGUF LoRA or edit bundles, and `--wsp-patch` accepts bundles on supported in-memory targets. [WSP CLI](docs/CLI_WSP.md)
- Fast speculative verification initially added shared K/V reads across dense flash decode rows (`Tq = 2..=4`) and share latent reads in matrix MLA decode (`Tq = 1..=4`). The MLA causal epilogue fences partial stores, and the flash split reducer checks NaNs by raw bits. [Attention contract](docs/fp-contract/attention.md#fast-multi-query-flash-decode)

- GLM-5.4 DSA indexer support for `glm5next` / `glm5-next`, including query-LoRA inputs, biased key LayerNorm, partial RoPE, and cached pre-rotated keys for `index_kpool = 1`. Main and MTP blocks support index sharing. [GLM-5 contract](docs/FP_CONTRACT_GLM5.md)
- GLM-5.4 `glm_loop` GGUF load and float HF conversion, including mixed MXFP8 routed experts, loop exit gates, inline NextN, and Two-Bank Sparse MLA across 106 logical slots for the 78-layer layout. [GLM-5 contract](docs/FP_CONTRACT_GLM5.md)
- Fast LFM2 ShortConv adds fused multi-token prefill and accepts F16 and BF16 activations as well as F32. For identical convolution inputs, prefill output and state match the T2 ShortConv bit-for-bit. The cached prefill state has its own allocation. [LFM2 contract](docs/FP_CONTRACT_LFM2.md)
- Native-F16 radix prefix reuse can share one KV trunk across serving slots with private tails. Fast grouped decode uses split-K MMA on eligible inputs, and `/metrics` reports dispatches, batched queries, estimated read savings, and resident trunk bytes. [Serving reference](docs/SERVE_REFERENCE.md#shared-radix-kv-trunks)
- Serving profiles `code`, `desktop`, and `team` cap cooperative prefill by decode-tile slack. `--metrics` reports piggybacked prefill and verified-token stalls. [Serving profiles](docs/SERVE_REFERENCE.md#serving-profiles)
- Multi-connection serving profile benchmarks cover coding swarms, best-of-N sampling, desktop coexistence and batch ETL, with optional llama-server comparisons. [Benchmark harness](docs/SERVE_TUNING.md#multi-connection-profile-benchmarks-scriptsbench_serve_profilespy)
- Fast GGUF MoE prefill can keep expert rows in bucket order through activation and projection, then combine them in route-slot order. [Permuted MoE contract](docs/fp-contract/moe.md#fast-permuted-x_perm---a_perm---y_perm---inv_perm-combine-t1-only)
- LoRA trainer checkpoints record the WSP patch digest and verify it before resume. [LoRA resume contract](docs/FP_CONTRACT_LORA_RESUME.md)
- WSP AlphaEdit and covariance caches. `wsp build-cov` produces a reusable `.cov` file for `edit --load-cov`, `unlearn`, and `implant`. `wsp probe-depth` reports per-layer log-probability differences. Low-rank edits use `edits.json` v3, and `apply-edits` accepts v2 and v3. [WSP CLI](docs/CLI_WSP.md#6-covariance-backed-edits-and-probes)
- `wsp verify-quant` accepts float GGUF references and Inkling 2 safetensors key aliases. Supply `--imatrix` to report pooled activation-weighted Edit-Delta SNR in dB and apply an inclusive `--min-act-snr-db` threshold (default 18 dB). [WSP CLI](docs/CLI_WSP.md#4-cli-rustymetal-wsp-verify-quant)
- Fast dense GGUF prefill uses `mm64_act` to fuse SwiGLU or GeGLU at 32 or more rows by default on supported Metal devices. The fused kernel applies the activation to f32 gate and up sums before narrowing the final result. [GGUF contract](docs/fp-contract/quant.md#t1-dense-gguf-mm64-and-fused-mm64_act-prefill)
- Fast GGUF MoE prefill adds 16-row bucketed matmul and fused gate/up activation on supported Metal devices. [MoE contract](docs/fp-contract/moe.md#fast-mm16-and-fused-mm16_act-prefill-t1-only)
- Standalone Fast GGUF MoE uses 32-row tiles above 32 routed rows per expert through 256, including the gpt-oss-20B prefill shape at 512 tokens. MXFP4 tiles use one f32 scale multiply and preserve the staged half bits. [MoE dispatch](docs/fp-contract/moe.md#fast-tiled-writeback) · [GGUF tile staging](docs/fp-contract/quant.md#t1-gguf-tile-staging)
- CPU-only builds on glibc Linux x86_64 and aarch64 for scanner checks. [Developer setup](docs/developing.md)
- Architecture dependency checks and a generated graph. [Architecture graph](docs/ARCHITECTURE_GRAPH.md)

- Inkling 2 and Inkling 2 Loop activation checkpointing (`eeef909f`, `98192c07`). Any positive `--checkpoint-every` uses sub-layer replay, including loop messages on later passes. Phase B training preflight estimates activation memory from logical slots, relative tables, depth blocks, loop messages, and rel-sink backward scratch. [Gradient checkpointing contract](docs/FP_CONTRACT_GRAD_CHECKPOINT.md)
- WSP session persistence and overlays (`f14b9e08`, `92c0a3d8`, `c4f39f47`). `wsp edit --session-state` and C11/Python save and load preserve ordered edits, MGS bases, and the collinearity floor in `session.json` v1. `--wsp-patch` replays edits from `edits.json` v2/v3 or `session.json` v1 in memory, including on serve with patch-aware KV cache fingerprints. [WSP CLI](docs/CLI_WSP.md)
- Exact LoRA resume (`8080f1e7`). Use `lora-train --max-steps-this-run K` to split a fixed `--steps N` schedule and `--resume DIR` to restore optimizer moments, step, seed, and data cursor. `--init-adapter DIR` loads PEFT weights and starts a fresh optimizer. [LoRA resume contract](docs/FP_CONTRACT_LORA_RESUME.md)
- Inkling 2 WSP (`8dfc4aa9`, `8e0455ff`). `wsp edit` supports multi-record T0 scoring, optional five-bucket domain filtering, physical layer selection, and a forward budget of `10..=2000`. Inkling 2 edits detach only the targeted weight family and layer. WSP can edit float targets in mixed HF checkpoints and write `edits.json`. [WSP CLI](docs/CLI_WSP.md)
- Query-tiled Exact rel-sink attention backward (`4efced76`, `f1eb3696`). The VJP uses 128-row query tiles, including a ragged final tile, and retains 0-ULP parity in the F32 and BF16 regression cases. `GatherLast` backward refuses scatter scratch above 512 MiB or `2^32 - 1` elements. [Gradient checkpointing contract](docs/FP_CONTRACT_GRAD_CHECKPOINT.md)
## [0.5.0] - 2026-12-23

### Added

- Gemma 4 fused norms (`78d458df`, `ExecMode::Fast` only): `FastMoeCombineRmsNorm`, `FastGemma4PostAttnNorms`, and `FastGemma4PostFfnNorms` run up to `FAST_GEMMA4_NORM_MAX_ROWS = 4096` rows (decode and `pp512`). `FAST_NORM_PAIR_MAX_ROWS` stays 16 for `FastNormAddNorm` / `FastAddRmsNorm`. `has_combine` folds MoE `down_exps_scale`, the `f32` combine, and `post_ffw_norm_2` into post-FFN when `top_k <= 16`. Fused combine+post-FFN is 0-ULP versus the two-dispatch Fast pair. Versus T2 Exact: `BF16`/`F16` at most 3 ULP, or 6 with folded `down_scale`; `F32` at most 16 ULP, or 32 with `has_ds` (`tests/gemma4_fast/fast_norms.rs`). Exact tier unchanged. No new tok/s ([FP_CONTRACT_GEMMA4.md](docs/FP_CONTRACT_GEMMA4.md), [MUSE_DECODE_FUSION.md](docs/MUSE_DECODE_FUSION.md)).
- TurboQuant KV runtime (`07c2f527`, `081e0c4a`; [FP_CONTRACT_TQ4.md](docs/FP_CONTRACT_TQ4.md), [fp-contract/kvcache.md](docs/fp-contract/kvcache.md)): SoA planes on `KvCache`, full-mode `Tq4` / `TqK8V4` eligible for `PagedKvPool` (`gather_layer` dequantises Q8 and inverse-rotates TQ4, 0-ULP against that definition), and v2 persistence (non-TQ4 files stay version 1 and `v1;` fingerprints). Full-cache flash is `T2FlashPrefillDecoded`. Affine `KvQuantize` / `KvDequantize` / `KvAttention` still refuse (`"... requires TQ4 SoA ops"`). The affine flash encoder still returns `"flash attention over TQ4 KV cache is not wired in Slice 1"`. Windowed flash, SWA, and `--context-shift` use `ERR_SWA_WINDOW_SHIFT`. The later CLI wiring accepts `tq4` and `tq-k8v4`.
- Multimodal projector and embedding flags (`68574e89`, `e7cb8483`; [FP_CONTRACT_AUDIO_MULTIMODAL.md](docs/FP_CONTRACT_AUDIO_MULTIMODAL.md), [FP_CONTRACT_EMBED_RERANK.md](docs/FP_CONTRACT_EMBED_RERANK.md), [FP_CONTRACT_ENCODERS.md](docs/FP_CONTRACT_ENCODERS.md)): repeatable `-mm` / `--mmproj` on `generate` and `serve`, `--allow-mmproj-mismatch`, `--embeddings` (0 slots), `--pooling auto|mean|cls|last|none`, HTTP 400 `context_length_exceeded` on over-long embeddings, and a draft-model refusal beside `--embeddings`. EuroBERT loads from GGUF (`general.architecture = "eurobert"`); `hf-to-gguf` still refuses it. Host T0 log-mel is implemented in `reference::audio`. Router `"mmproj"` is a string or an array; the idle media budget is 256 MiB times the modality count.
- Inkling 2 Hugging Face mixed-precision load and streaming export (`27c8e600`, `3f0d7610`; [FP_CONTRACT_INKLING2.md](docs/FP_CONTRACT_INKLING2.md) §8): `LlamaModel::load` accepts `model_type` / `text_config.model_type` `inkling2`, `inkling2_loop`, `inkling2_text`, and `inkling2_loop_text`. Experts follow `hf_quant_config.json` (`NVFP4` with `amax_denominator`, `MXFP8` as `F8_E4M3` + OCP `ue8m0`, or float). Quantised or vision/MTP checkpoints copy mapped floats into owned storage before the mapped window is dropped. `rustymetal hf-to-gguf --outtype f16|bf16|f32` streams the directory (`--text-only` required when `model.visual.*` is present; `mtp.safetensors` skipped; `--ple-only` refused). `quantize --type f16|bf16|f32` uses that converter with `text_only: false`; a quantised `--type` does not.
- LoRA / AdamW gauge fixes (`62488aac`; [FP_CONTRACT_DORA.md](docs/FP_CONTRACT_DORA.md), [FP_CONTRACT_LORA_DROPOUT.md](docs/FP_CONTRACT_LORA_DROPOUT.md)): GGUF LoRA Q/K `lora_b` rows are un-permuted for `general.architecture` `llama`, `mistral3`, and `ministral3`. `AdamW::wd_mults` zeros decay on non-`zc_raw` 1-D norms, linear biases, DoRA `m`, IA³ `l`, and 1-D `modules_to_save` norms. Inkling 2 Loop (`num_passes > 1`) scales core-layer learning rates by `1/num_passes` and folds later loop passes into the Philox dropout key (`pass == 0` stays the previous key). `lora-train` and `dpo-train` take `--dora-skip-normed` (requires `--dora`). Tied full-train export skips a stale `lm_head.weight` passthrough.
- Weight-space chain rule (`ba1bc9f9`; [FP_CONTRACT_WSP.md](docs/FP_CONTRACT_WSP.md), [FP_CONTRACT_ABLITERATE.md](docs/FP_CONTRACT_ABLITERATE.md)): pre-`o_proj` tap `attention_o_inputs_at` (`o ⊙ σ(gate)` when an output gate is present), `g^2` pullback MGS on Gemma 4 and Inkling 2, `layer_output_scale` in `effective_dir_f64`, and norm-preserve caps (`0.15` relative floor, ratio at most `2.0`) on WSP column edits and abliterate `NormPreserving`. `AddRank1` is refused on Gemma 4 and Inkling 2. `sigmoid_pre_input` MoE and a non-zero dense bias are refused.
- Inkling 2 weight-space patching and APFS CoW GGUF export (`0f7ea278`, `c3f7cb94`; [FP_CONTRACT_WSP.md](docs/FP_CONTRACT_WSP.md) §9, [CLI_WSP.md](docs/CLI_WSP.md)): `rustymetal wsp auto-deloop`, `edit`, and `apply-edits` accept a dense `F32`/`F16`/`BF16` safetensors directory or a single-file mixed-float `.gguf`. `--save-gguf <file>` exports a float-patched GGUF (`save_patched_gguf_cow`, `CLONE_NOFOLLOW_ANY`, 8 MiB streaming fallback only on errno `1|13|18|22|45|78`) and is mutually exclusive with `--save-checkpoint` and `--copy-shards`. Multi-shard GGUF export is refused (`save_patched_gguf_cow: multi-shard split GGUF ({n} shards) is not supported (deferred)`). Inkling 2 `--target dense` is refused; `--target attention` defaults `--top-cols` to `24` when omitted (`64` otherwise). `total_model_params` counts both halves of a split-expert GGUF view via `GgufWeight::logical_ptr_id`. Quantized safetensors outside the Inkling 2 mixed HF path, attached LoRA, and the architectures named by `check_wsp_supported` are refused.
- Block-H64 Stage-1 TurboQuant KV (`82616757`, review fixes `8ec1d046`; [FP_CONTRACT_TQ4.md](docs/FP_CONTRACT_TQ4.md)): `reference::tq4` plus T2 `kv_tq4.metal` and T1 `flash_decode_tq4_t1.metal` for `Tq4` and `TqK8V4`, `D in {64, 128, 256, 512}`. At that commit the public affine `KvQuantize` / `KvDequantize` / `KvAttention` prims and flash refused those modes. The later runtime bullet above keeps the affine-prim refusal and the affine flash-encoder string, and accepts full-cache flash through `T2FlashPrefillDecoded`. The later CLI wiring accepts `tq4` and `tq-k8v4`.
- Sprint C2 Fast decode fusions (`500db715`, `ExecMode::Fast` only; [fp-contract/fast_matmul_add_and_glm4.md](docs/fp-contract/fast_matmul_add_and_glm4.md)): `Prim::FastGgufMatmulAdd` (0-ULP versus unfused Fast), `Prim::FastMlaKvPrep`, `Prim::FastMoeCombineSigmoid` with shared-expert and residual adds, and `Prim::FastAddRmsNorm` wiring. No new tok/s in this note.
- macOS C API packaging (`4ce8ac45`): `RX_CAPI_ABI_VERSION = 1` and `rx_abi_version()`; Python `abi_version()` / `EXPECTED_ABI_VERSION` refuse a missing or mismatched symbol before any other bind. `crates/capi/build.rs` sets the cdylib install name to `@rpath/librustymetal_capi.0.dylib` and exports only the `rx_*` functions declared in `include/rustymetal.h`. `crates/capi/rustymetal.pc.in` is the pkg-config template. `scripts/sign-release.sh` stages `rustymetal-<version>-darwin-arm64` (CLI, versioned dylib, header, `rustymetal.pc`), checks install name and `_rx_*` exports, and writes `.tar.gz` / `.zip` / `.sha256`. Dry-run is the default without a signing identity. Python on darwin arm64 also searches `/opt/homebrew/opt/rustymetal/lib` and `/opt/homebrew/lib` ([capi.md](docs/capi.md), [RELEASING.md](docs/RELEASING.md)).
- NemoChonk adds native T2 GDP-3 and T1 GPU paths for GDP-3, fused GGUF routed-expert ClampedReLU2 at clamp 16, and FP32 DSA decode. T2 GDP and both T1 GPU GDP kernels preserve the raw input-state bits on all-pad rows. [NemoChonk contract](docs/FP_CONTRACT_NEMOCHONK.md)
- NemoChonk / Mistral 5 Slice 1 (`41085f7a`, review fixes `19dae5d7`): T2 exact forward for `general.architecture = "nemochonk"` (Nano 95B-A7B, Flash 422B-A24B), streaming `hf_to_gguf` (default pre-tokenizer `tekken`; `consolidated-*.safetensors` refused), and the `nemochonk` serve sampling preset. Inline MTP blocks are skipped. LoRA, full fine-tuning, WSP, residual steering and `excise_model` are refused ([FP_CONTRACT_NEMOCHONK.md](docs/FP_CONTRACT_NEMOCHONK.md)).
- Gemma 4 Fast decode Sprint C1 (`193c795c`, `ExecMode::Fast` only): Q4_0 MoE `t1_moe_gguf_q40_qmv` introduced width-based scheduling (extended in the MoE and Q4_0 update below); `Prim::FastMoeRouteSoftmax` (`E <= 512`, `top_k <= 16`); `Prim::FastGemma4PostFfnNorms`; Split-K FlashDecoding writes the output directly when `splits == 1`, and the split floor is 16 keys when `D == 512 && rows <= 16`. Exact tier unchanged. No new tok/s ([FP_CONTRACT_GEMMA4.md](docs/FP_CONTRACT_GEMMA4.md), [MUSE_DECODE_FUSION.md](docs/MUSE_DECODE_FUSION.md)).
- Mistral v15 / NemoChonk `reasoning_effort` (`serve/chat/mistral_effort.rs`): templates that contain `[MODEL_SETTINGS]` and `low` or `max` map `none` / `off` / `minimal` / `low` to `low`, `medium` / `high` to `high`, and `xhigh` / `max` to `max` (default `high`; `low` when thinking is disabled). Small 4 stays `none` / `high`. Unknown words are left for the template ([SERVE_TOOLS.md](docs/SERVE_TOOLS.md)).
- Tekken pre-tokenizer (`llama.cpp` #30787): `Pattern::Tekken` keeps combining marks out of the punctuation class. `hf_to_gguf` accepts `--pre tekken` as well as `pixtral` (`tokenizer.rs`). The `hf-to-gguf` and `quantize` help strings still print the list without `tekken`. K-quant mixes are 19 architectures (`nemochonk` added). Quantisation exclusions now also keep `hc_*_mix.weight` and `indexer.attn_q_b` / `indexer.attn_k` / `indexer.proj` weights in the source type, and a MoE `ffn_down` layer may sit in `0 .. block_count + nextn_predict_layers` ([FP_CONTRACT_GGUF_QUANT_EXT.md](docs/FP_CONTRACT_GGUF_QUANT_EXT.md)).
- Fast Q4_K single-token decode (`de8c5bfa`, then `0db5743a`): dense `gguf_q4k_t1.metal` and MoE `moe_q4k_t1.metal` now use 8 lanes per super-block, `uint4` loads, no lane shuffles, and a localized per-super-block pairwise regroup ([fp-contract/fast_q4k.md](docs/fp-contract/fast_q4k.md), [QUANT_LAYOUT.md](docs/QUANT_LAYOUT.md)). `spillcheck` asserts 614 decode kernel names and 612 without simdgroup bf16 (`crates/kernels/src/bin/spillcheck.rs`; 601 / 599 before the Gemma 4 C1 kernels).

### Changed

- Parallelized T1 sealed Block-H64 KV decode and prefill (`flash_decode_sealed_tq4_t1.metal`,
  `flash_prefill_tq4_t1.metal`): Fast decode shares decoded K/V across up to 4 GQA query rows at
  D=64/128, 2 at D=256, and 1 at D=512 across 4 SIMD groups (8 half-SIMD key workers at D=64) with
  occupancy-aware 64-token split-K and 128-thread 4-row merges; Fast prefill uses staged FP32 8×8
  SIMD-group matrix multiply (32-row tiles at D=64/128 with 8-row waves at D=128; 8-row tiles at
  D=256/512) with scalar PV fallback on causal tiles containing non-finite values, zero register
  spills across all 44 sealed T1 pipelines, and fail-closed threadgroup/buffer-limit dispatch
  guards. [KV contract](docs/fp-contract/kvcache.md#sealed-block-h64-global-kv)

- Atomic single-chunk hybrid checkpoints stage overwritten GPU model-defined SWA ring rows
  through host UMA when total saved bytes are at most 64 KiB (`try_host_snapshot_swa`), and
  Inkling 2 GPU `MultiTurn` KV estimates bill at least one chunk of SWA rollback storage.
  The shared per-depth speculative EWMA controller tracks up to 8 depths (`MTP_MAX_EWMA_DEPTH = 8`)
  with resolved context and live-slot ceilings (`bounded_depth_cap`).
  [KV contract](docs/fp-contract/kvcache.md#model-defined-swa-rings) ·
  [MTP depth contract](docs/FP_CONTRACT_SAMPLING_EXT.md#4-mtp-depth-and-draft-head-in-serve)

- JSON Schema compilation rejects non-null string and numeric bounds alongside
  `$ref` and on untyped nodes, including inferred objects and arrays.
  [Grammar contract](docs/FP_CONTRACT_GRAMMAR_MASK.md#4-vocabulary-byte-mapping-and-fail-closed-json-schema--gbnf-subset)
- Bounded JSON Schema integers round fractional lower endpoints up and upper
  endpoints down from the exact decimal text. Bounded `number` schemas require
  integral endpoints. [Grammar contract](docs/FP_CONTRACT_GRAMMAR_MASK.md#4-vocabulary-byte-mapping-and-fail-closed-json-schema--gbnf-subset)
- HF WSP bundle publication attempts descriptor-relative rollback after a hard
  parent-directory sync failure. [Publication contract](docs/FP_CONTRACT_WSP.md#hf-bundle-directory-publication)
- Inkling 2 Exact relative-sink attention keeps 32-key PV tiles across a wrapped KV seam,
  preserving the logical order of the FMA chain. [Inkling 2 contract](docs/FP_CONTRACT_INKLING2.md)
- The static serving solver accounts for KV backing and decode traffic separately, including
  GLM-5 MLA, DSA, and KDA. The tuner and schema-v2 profile reader accept a 2,048-token
  prefill chunk. [Serving tuning](docs/SERVE_TUNING.md#header-only-memory-sizing-api)
- Runtime KV estimates include model-defined SWA backing and rollback, plus GLM-5
  latent and indexer backing, KDA state, and GLM Loop staging.
  [SWA estimates](docs/fp-contract/kvcache.md#model-defined-swa-memory-estimates) ·
  [GLM-5 estimates](docs/FP_CONTRACT_GLM5.md#runtime-kv-memory-estimate)
- DPO reference-cache publication propagates temporary-file open and sync errors before
  rename. REAP collection refuses overflowing token offsets and counters, and abliteration
  repetition detection returns false for an overflowing span.
  [DPO cache](docs/FP_CONTRACT_DPO.md#4-reference-nll-cache---cache-ref-logprobs) ·
  [REAP accumulation](docs/FP_CONTRACT_PRUNE.md#31-fixed-iteration--rounding-order) ·
  [Abliteration verification](docs/FP_CONTRACT_ABLITERATE.md#phase-5b-verification-harness-rustymetalabliterateverify)

- Exact Inkling 2 relative-sink attention computes physical key rows before the tiled score loop.
  The standard and wide Metal PV kernels read each visible KV ring segment contiguously and
  carry one FMA chain per output across the seam in logical key order.
  [Inkling 2 contract](docs/FP_CONTRACT_INKLING2.md#2-per-head-l2_clip-log-scale-tau-relative-position-bias-and-dynamic-sinks)

- Eligible Fast dense GGUF prefill uses `mm32` for F16 and BF16 output with
  1–512 batch-inclusive coarse tiles when split-K is not selected.
  [GGUF dispatch contract](docs/fp-contract/quant.md#t1-dense-gguf-mm64-and-fused-mm64_act-prefill)
- `rustymetal --help`, `generate --help`, and `serve --help` group commands and flags.
  Positive `--kv-sinks` requires `--kv-window` in generate and serve, with equivalent
  validation for router JSON. [CLI reference](docs/CLI_REFERENCE.md)
- TQ4 and TqK8V4 protect the first and last attention slots. Serve can rebuild
  eligible legacy v2 states from their saved tokens in bounded prefill chunks.
  [TurboQuant contract](docs/FP_CONTRACT_TQ4.md)
- The decoder exposes `ArchId` and `ArchCapabilities`. gpt-oss refuses KV window
  and quantisation overrides. Uncached generic forwards keep eligible Fast
  preparation and residual fusions, and Nanbeige applies its inter-pass norm.
  [Capabilities](docs/developing.md#architecture-capabilities) · [Attention contract](docs/fp-contract/attention.md)

- Fast single-model `serve` applies compatible `serve_knobs` from a matched tune profile after explicit CLI settings. `tune --profile` uses the serving profile names and maps deprecated names to their equivalents. [Serving tuning](docs/SERVE_TUNING.md#tier-t1-tune-profile)
- `tune` measures serving shapes before kernel thresholds, including native batched
  decode and eligible inline MTP. It can probe a second, longer context with
  `--long-ctx` and tune the GGUF MoE bucket crossover. Matching Fast `generate` and
  `serve` profiles can select compatible attention implementations.
  [Measurement rules](docs/SERVE_TUNING.md#generating-a-tune-profile)
- `generate` and `serve` share external-draft option aliases and refuse combining an external draft with positive `--mtp`. GGUF offload commands also accept byte-sized `--mem-budget`, and `daemon` accepts `--parallel` for slots. [CLI reference](docs/CLI_REFERENCE.md)
- GLM-5 mHC session restore refuses saved MGS bases. Portable WSP export refuses `ProjectColumns` on multistream GLM, including hybrid tags. Gemma 4 PLE and KV-sharing variants refuse activation checkpointing in the traced adapter forward. [WSP](docs/FP_CONTRACT_WSP.md) · [Checkpointing](docs/FP_CONTRACT_GRAD_CHECKPOINT.md)
- `generate` exits with status `2` for unknown short flags, repeated model flags, or extra positional arguments. Use `--` before a prompt that begins with a dash. [Generate CLI](docs/CLI_REFERENCE.md#11-rustymetal-generate-cli-reference)
- `tune` exits with status `2` for `--exact`, `--t2`, and `--cpu`. With `--no-tune-profile`, it logs the reset to static T1 defaults and continues tuning. [Tune CLI](docs/CLI_REFERENCE.md#99-rustymetal-tune)
- `daemon start` and `daemon restart` exit with status `2` if serving arguments after `--` include daemon-managed model, bind, alias, context-size, slot, or API-key flags, or `--models-config`. [Daemon CLI](docs/CLI_REFERENCE.md#96-rustymetal-daemon-up-down)
- GPU profiling labels distinguish actual T1 Fast flash attention dispatch from its T2 fallback.
- `bench --share` reports curl and HTTP upload failures with specific diagnostics and limits the transfer time and response size. [Benchmark CLI](docs/CLI_REFERENCE.md#95-rustymetal-bench)

- The C ABI now updates the WSP dirty flag and invalidates existing KV-cache handles when a failed apply or rollback may have changed weights. [C ABI weight-edit sessions](docs/capi.md#weight-edit-sessions-weighteditsession-rx_wsp_)
- `wsp verify-quant` reads selected tensors from their owning GGUF shards, flags NaN p05 as a failed gate, and rejects non-finite pooled powers with imatrix weighting. The GGUF imatrix reader rejects non-finite counts before integer conversion. [WSP CLI](docs/CLI_WSP.md#4-cli-rustymetal-wsp-verify-quant)
- Fast dense GGUF `mm64` uses a 32-wide K tile, 128 threads, and 10 KiB of static threadgroup memory. [GGUF contract](docs/fp-contract/quant.md#t1-dense-gguf-mm64-and-fused-mm64_act-prefill)
- Fast dense GGUF `mm32` drains results in simdgroup-local strips and uses 7,680 B of static threadgroup memory. [GGUF `mm32` contract](docs/fp-contract/quant.md#t1-dense-gguf-mm32-prefill)
- Architecture policy makes imports from lower layers into HTTP serving (M7) and CLI binaries (M8) hard violations. [Developer rules](docs/developing.md#engineering-rules)
- Fast split-K MLA decode accumulates NaN flags without a per-key branch in both the vector and scalar paths (`63a82d7a`). Regression cases cover RoPE-tail NaNs followed by finite keys and canonical F16 and BF16 output NaNs in both paths. [MLA attention contract](docs/fp-contract/attention.md#multi-head-latent-attention-mla)
- Fast GGUF matmul specializes half-tile staging for Q5_K, Q8_0, Q4_0, MXFP4 and NVFP4 and vectorizes low-bit unpacking. FP4 zero-code bits and the Q5_K staging order are covered by regression tests. [Tile contract](docs/fp-contract/quant.md#t1-gguf-tile-staging)
- Fast matmul profiles label eligible single-row matvecs `t1_dense_mv_nc` or `t1_dense_mv_kc`. [Performance notes](docs/PERFORMANCE_NOTES.md)
- Reject overflowing GGUF tensor shapes and invalid KV restore shapes. Concurrent KV saves use separate temporary files. Check typed C ABI outputs for alignment and reject non-finite GGUF Unigram scores. The Jinja2 chat-template engine enforces parsing and rendering bounds. [KV persistence](docs/SERVE_PERSISTENCE.md), [C ABI](docs/capi.md), [Chat templates](docs/SERVE_REFERENCE.md#chat-template-limits)
- Last-row batch decode (`1cf45781`). Single-slot speculative capture and per-slot fallback apply last-row selection before final norm and `lm_head` while retaining applicable speculative state capture for the full span. [KV cache contract](docs/fp-contract/kvcache.md)
- AdamW rejects non-finite base learning rates and weight decays before advancing the step or updating moments, including when per-parameter multipliers are absent (`b3612e05`). [AdamW contract](docs/FP_CONTRACT_DORA.md)
- MoE and Q4_0 kernels (`25db3751`, `a0fb809f`). GPU expert bucketing uses threadgroup SRAM
  through 512 experts and device memory above that. Fast MoE tiled matmul writes four columns
  at a time when `N % 4 == 0`. Fast Q4_0 expert QMV adds `nr4_sg2` for `N >= 2048 && K <= 1024`,
  and dense Q4_0 QMV and QMV+add select `nr3_sg4` for `N >= 65536`.
  [Performance notes](docs/PERFORMANCE_NOTES.md#gemma-4-fast-decode-slice-1-kernels-december-2026)

### Added (models)

- Gemma 4 KV-sharing Per-Layer Embedding (PLE) checkpoints `gemma-4-E4B-it` and `gemma-4-E2B-it` (Slice 1; [contract](docs/FP_CONTRACT_GEMMA4.md) §2.1, §3.5): `num_kv_shared_layers` (`gemma4.attention.shared_kv_layers`) donor-only KV sharing — the last $N_{\mathrm{shared}}$ layers are `[Q]`-only and attend read-only over the same-kind donor's post-RoPE `(K, V)` appended in the current pass (`KvCache::attend_readonly`, zero cache append), `KvCache` allocates `first_kv_shared = L - N_shared` slots; Per-Layer Embeddings Stage A (precomputed once before layer 0) and Stage B (three-rounding gated injection, §3.5.2) for `hidden_size_per_layer_input > 0`; double-wide shared-layer MLP (`use_double_wide_mlp`, `2 * intermediate_size`); upstream Gemma 3n GGUF stems (`per_layer_token_embd.weight`, `per_layer_model_proj.weight`, `per_layer_proj_norm.weight`, `blk.{i}.{inp_gate,proj,post_norm,layer_output_scale}.weight`) and scalar-or-array `gemma4.feed_forward_length`; per-layer `head_count_kv` (donor homogeneous, shared layers inherit the donor's; `attention_k_eq_v = false` + `num_global_key_value_heads: null`). New host-only `crate::ple::PleTable` (shared with Qwen4 PLE) opened through `filemap` window barriers (`0 B` Metal allocation, `--no-mmap` reads the barrier span once into an owned `Arc<Box<[u8]>>`; W1 warning when mmap is unavailable). GGUF PLE quant floor `{F32, F16, BF16, Q8_0, Q6_K, Q5_K, Q4_K}` (**R9**). Slice 1 refusals: `B > 1` batched decode (**R10**), `serve --slots > 1` (**R11**; `--slots auto` resolves to 1), `imatrix` / `imatrix::collect::gemma4` (**R15**), PLE projections as LoRA `target_modules` (**R14**), and `merge_into(..., Some(target_dtype))` on PLE models (**R14**). Tests: `tests/gemma4_fast/ple_kvshare.rs`, `tests/gemma4/parity.rs`, `tests/alloc_counters/gemma4_zero_copy_memory.rs` (window barrier, `--no-mmap`, 0-ULP parity).
- Liquid AI LFM2-8B-A1B (`lfm2moe`; the dense `lfm2` layout too): gated short-convolution and q/k-normed RoPE attention
  layers with dense and sigmoid-routed MoE feed-forwards, the `lfm2` pre-tokenizer, GGUF only
  ([contract](docs/FP_CONTRACT_LFM2.md)). It runs on the Nemotron-H block machinery (two blocks per layer), so it
  shares its cache, prefix reuse and refusals (no LoRA, steering, speculative decoding or context shift). The chat
  template in the repository is a clean-room stand-in (the real one is under the LFM Open License); its Pythonic
  tool calls are parsed by `ToolFamily::Lfm2` ([SERVE_TOOLS.md](docs/SERVE_TOOLS.md)).

### Added

- `rustymetal daemon` (`up` / `down`), `launch` / `disconnect`, and `setup` ([CLI_REFERENCE.md](docs/CLI_REFERENCE.md) §9.6–§9.8). `daemon start` runs a background `serve --metrics`. State is `$XDG_STATE_HOME/rustymetal` or else `$HOME/.local/state/rustymetal` (`0700` directory; `0600` `serve.pid`, `serve.json`, `serve.log`). The API key is CLI `--api-key`, else `RUSTYMETAL_API_KEY`, else `config.json`, and reaches the child only as `RUSTYMETAL_API_KEY` (`serve.json` stores `api_key_set` only). `rustymetal serve` itself uses that env var when `--api-key` is omitted (empty env ignored; `serve` does not read `config.json`). A non-loopback bind without a key exits `2` unless `--allow-unauthenticated-bind`. `daemon restart` validates the new plan before stopping: `--dry-run`, a bad flag, a bind or [passthrough refusal](docs/CLI_REFERENCE.md#96-rustymetal-daemon-up-down), or a missing model leaves the running process and state files untouched. `stop` waits `5000` ms by default (`--timeout-ms` minimum `50`); `restart` uses that default and has no timeout flag. Identity is saved `start_abstime` plus `proc_name == "rustymetal"`. A mismatch clears state and does not signal. `EPERM` does not clear state (`daemon: cannot verify pid <PID> (EPERM); not signaling`). `launch` starts `claude` or `aider` against the local server (placeholder token `rustymetal` when no key is set) and patches `opencode`, `cline`, `open-webui`, and `editor`. `manifest.json` is saved before the live config is replaced. `disconnect` restores only when the file still matches `patched_sha256`, unless `--force`. `setup` maps unified memory to catalog tiers from `8-18 GB` through `96-128+ GB` with zero network I/O. A non-TTY without `--yes` or `--dry-run` exits `2`. Tests: `crates/rustymetal/tests/cli_suite/consumer_s3.rs`.
- `rustymetal status` ([CLI_REFERENCE.md](docs/CLI_REFERENCE.md) §9.4): loopback dashboard for a running `serve`. Polls `GET /health`, `/props`, `/slots`, and `/metrics`, sending `Authorization: Bearer` when an API key is set on the CLI, in `RUSTYMETAL_API_KEY`, or in `config.json`. Flags: `--host`, `--port`, `--api-key`, `--pid` (else the managed `serve.pid`), `--watch`, `--interval-ms` (default `1000`, minimum `50`), `--json`. A server started without `--metrics` answers `501` and `status` exits `0` with `"metrics_enabled": false` or the line `metrics: disabled (start serve with --metrics)`. Darwin `proc_pid_rusage` `EPERM` prints `status: note: process footprint unavailable for pid <PID> (EPERM)` on stderr and continues. `NO_COLOR` and a non-TTY emit no ANSI.
- `rustymetal bench` ([CLI_REFERENCE.md](docs/CLI_REFERENCE.md) §9.5, [FP_CONTRACT_EVAL.md](docs/FP_CONTRACT_EVAL.md)): consumer ScoreCard (`scorecard-v1`; weight class from `file_bytes / 1e9`, `Everyday` `<= 6.2`, `Pro` `<= 25.0`, `Ultra` above that) plus Apple Silicon throughput (`--ctx` `8192`, `--pp` `512`, `--steps` `64`; `--ctx 32768` adds a 32K decode). Timing defaults to `ExecMode::Fast`; `--exact` / `--t2` / `--cpu` time in Exact. `--eval` runs the four `eval-v1` gates (`code`, `math`, `niah`, `tool_call`) in `ExecMode::Exact` + `AttnImpl::Exact` + `MatmulImpl::Exact`, greedy `temperature=0`, `seed=0`, `enable_thinking=false`, and `strftime_now` pinned to `2026-01-01T00:00:00Z`. `--share` requires `--eval`, a zero-PII self-check, and a TTY `[y/N]` or `--yes`, then posts canonical `rustymetal-lb-v1` JSON to `https://rustymetal.org/api/v1/leaderboard`. `--dry-run` prints that JSON and does not open the network. The ScoreCard stays local and is not part of `payload_sha256`. Tests: `crates/rustymetal/tests/bench_share.rs`, `site/leaderboard/test_lb_server.py`.
- Model-aware `serve` sampling defaults ([SERVE_REFERENCE.md](docs/SERVE_REFERENCE.md#sampling-defaults)): chat endpoints resolve omitted sampler fields as request, then CLI / `--models-config` `"sampling_defaults"`, then HF `generation_config.json` (safetensors directories only, at most 1,048,576 bytes, bad files warned and skipped), then an architecture preset (`qwen4exp`, `qwen35`, `qwen3`, `gemma4`, `lfm2`, `nemochonk`; the alias string is never a tag), then `SamplerChainParams` defaults. Flags: `--no-arch-sampling-defaults`, `--temp` / `--temperature`, `--top-p`, `--top-k`, `--min-p`, `--presence-penalty` / `--pres-penalty`. The router object also accepts `frequency_penalty`, `repeat_penalty`, and `repeat_last_n`. `GET /props` is one serializer for the single-model server and the router. A bidirectional encoder refuses the new flags. Tests: `crates/rustymetal/tests/sampling_suite/sampling_presets.rs`.
- Host diagnostics and local model management (`rustymetal doctor`, `rustymetal models`, `rustymetal config`; [CLI_REFERENCE.md](docs/CLI_REFERENCE.md) §9). `doctor` is a zero-network host and header-only checkpoint check (`--json`, `--models-dir`). `models` is `list` (optional `--catalog`), `pull`, `use`, `info`, and `rm`. `pull` uses absolute `/usr/bin/curl` with HTTPS-only proto flags, at most five manually checked redirects, and a Hugging Face host allowlist; `HF_TOKEN` is sent only to `huggingface.co` / `hf.co`. The `.part` file is opened `O_NOFOLLOW` and hashed with `Sha256::update_reader` (1 MiB chunks) on that descriptor. `rm` refuses symlinks and directories that are not HF Safetensors checkpoints (`config.json` plus `model.safetensors` or `model.safetensors.index.json`), and removes split siblings of a `-00001-of-NNNNN` primary only when the shard count is in `2..=1024`. `config` stores `schema_version: 1` at `$XDG_CONFIG_HOME/rustymetal/config.json` (mode `0600`, `api_key` masked). Tests: `crates/rustymetal/src/bin/cli/tests.rs`, `tests/cli_suite/consumer_s1.rs`.
- Pageable host-RAM turn-rewind ring on `rustymetal serve` (Slice 1; [fp-contract/kvcache.md](docs/fp-contract/kvcache.md), [SERVE_REFERENCE.md](docs/SERVE_REFERENCE.md)). `--rewind-slots N` is `0..=16` (default `4`, `--low-mem` `1`, `0` off) and `--rewind-budget-mib MIB` defaults to `512` (`--low-mem` `128`, `0` off). The same knobs are `rewind_slots` and `rewind_budget_mib` in `--models-config`. Full-mode caches with recurrent state (linear state, Qwen4 PLE conv, Qwen4 previous tokens, Inkling 2 shortconv) store a pinned prefix anchor and a turn-end snapshot in host `Box<[u8]>` (`0 B` wired Metal while inactive). Prefix reuse off (`--kv-window` or dynamic NTK) disables the ring and logs `rewind ring disabled: prefix reuse is disabled for this model / KV mode`. A snapshot that fails or exceeds the budget is dropped and the request continues; a rejected restore falls back to a fresh prefill. `GET /slots` adds `rewind_ring_entries`, `rewind_ring_cap`, `rewind_ring_bytes`, `rewind_ring_hits`, and `rewind_anchor_tokens`. `--metrics` adds `rustymetal:rewind_ring_hits_total`, `rustymetal:rewind_ring_misses_total`, `rustymetal:rewind_ring_evictions_total`, `rustymetal:rewind_ring_bytes`, and the router `rustymetal:model_rewind_ring_*` series. Encoder servers refuse `--rewind-*`. Tests: `tests/kvcache/turn_rewind_ring/`.
- NVMe SSD MoE hot-expert slot pool & layer double-buffer (Slice 2; [FP_CONTRACT_SSD_OFFLOAD.md](docs/FP_CONTRACT_SSD_OFFLOAD.md) §6): new `crates/rustymetal/src/moe_store/` (`arena.rs` per-component `ComponentPoolKey` slot arenas, `layout.rs` 3-way verbatim / repacked-interleaved / repacked-split expert format classification, `partition.rs` resident-vs-offloaded layer partitioning, `repack.rs` single-expert repack, `format_ops.rs` `NVFP4` `.scale` folding + dense cast, `eval_node.rs` `MoeOffloadStore`, `dispatch_arch.rs` per-architecture offloaded MoE dispatch, `gguf_load.rs`/`gguf_scan.rs` planner + loader, `prefill_ring.rs`/`prefill_bank.rs`/`prefill_worker.rs` prefill staging) and `offload/{plan,report,slot_dir}.rs` (`plan_auto_offload` rung planner `AllResident` → `StreamEngramOnly` → `HybridMoePool` → `SequentialLayerDoubleBuffer`, deterministic 2Q-LRU `MoeSlotDirectory` with two-pass hit pinning and two-phase `reserve`/`commit`/`rollback_misses`, `OffloadReport` `RX_STATS=1` plan line). `--offload moe` and `--offload layer` now load instead of being refused as deferred; `--offload auto` can reach Rungs 2–3. New flag `--pin-moe-layers L0,L1,...` on `generate`, `eval-ppl`, `serve` (single-model) and `bench-decode`; offloaded MoE layers default auto-MTP to `0` drafts unless `--mtp K` is given. Tests: `tests/offload/moe_store_slice2.rs`, `tests/offload/moe_parity.rs`, `tests/offload/moe_fp_rework.rs`, `tests/offload_moe_safety_rework.rs`, `tests/offload/cli_refusals.rs`, `tests/alloc_counters/leaks.rs`.
- Speculative cross-layer MoE router lookahead (Slice 3; [FP_CONTRACT_SSD_OFFLOAD.md](docs/FP_CONTRACT_SSD_OFFLOAD.md) §7): on Rung 2 `HybridMoePool` decode with `T ∈ 1..=4`, `Gguf` load calls `moe_store::attach_model_lookahead` unless `RX_MOE_LOOKAHEAD=0`, the store has no offloaded layers, or the rung is not `HybridMoePool`. A host-only `LookaheadStagingPool` (default `16 MiB`, hard cap `8–16 MiB`, zero Metal `HostMem`, zero `unsafe`) prefetches predicted experts up to `max_hop_distance = 2` (`DEFAULT_BASE_PREFETCH_K = 2` in `Sustain`, `DEFAULT_BOOST_PREFETCH_K = 4` in `Boost`). The T0 host predictor (`LookaheadRouterWeights::predict_candidates_t0`, `reference::ops::sqrt_f64` and `reference::rope::exp_f64`) attaches resident routers for Gemma 4, Inkling 2 (including `inkling2_loop`), DeepSeek2, GLM-5, Nemotron-H, LFM2-MoE (logical layer `k` with `n_phys = layers / 2`, router read from FFN block `layers[2 * k + 1]`), and standard sparse-MoE decoders. Contract §7 requires lookahead on and off to be `0-ULP` (`to_bits()`) and `MoeSlotDirectory`-identical under `ExecMode::Exact`. `num_experts > u16::MAX` fails closed with `moe_lookahead: num_experts ({n}) exceeds u16::MAX`. When any prediction was dispatched, `RX_STATS=1` prints `offload: lookahead dispatched {d} hits {h} misses {m} hidden_cold_misses {c} abandoned {a}` as the runtime drops. Tests: `tests/offload/addressing_and_lookahead.rs`, `tests/offload/lookahead_attach.rs`.
- Hugging Face Gemma 4 SPM-BPE `tokenizer.json` (`Tokenizer::from_file`; [FP_CONTRACT_GEMMA4.md](docs/FP_CONTRACT_GEMMA4.md) §4): `tokenizer/spm_bpe.rs` (rank-based merges with a packed `(left_id, right_id)` table, `<0xXX>` byte fallback, `▁` space escaping) and `tokenizer/load.rs` validation of the HF Gemma 4 normalizer / pre-tokenizer / decoder / BPE model shape (`Replace(" ", "▁")`, `Sequence([Replace("▁", " "), ByteFallback, Fuse])`, `byte_fallback: true`, no dropout / `ignore_merges` / affixes). Added tokens are matched verbatim; `normalized: true` added tokens are refused. Tests: `tests/hf_convert/hf_gemma4_tokenizer.rs`.
- RustyMetal Apple silicon leaderboard (`site/leaderboard/`): pure-stdlib `ThreadingHTTPServer` + SQLite WAL backend (`lb_server.py`, `SCHEMA_VERSION = "rustymetal-lb-v1"`, `schema.sql`) serving `GET/POST /api/v1/leaderboard`, `GET /api/v1/leaderboard/<id>`, `GET /benchmarks.json`, `/llms.txt`, `/llms-full.txt` and a static textContent-only UI (`web/`); canonical 3dp JSON + `eval_sha256`/`payload_sha256` verification, 16 KiB body cap, `Content-Length` required (411/413), NaN/Inf/depth/duplicate-key rejection (400), `CapacityExceededError` (503), `IdCollisionError` (409), `eval.gates` order canonicalisation, bounded ints and IPv6 `/64` daily HMAC rate limiting (429 + `Retry-After`), ETag/304 feeds. `sync_history.py` projects `benchmarks/history.jsonl` `status == "ok"` rows as `official_ci`; `deploy/{rustymetal-lb.service,nginx-leaderboard.conf}`. Tests: `site/leaderboard/test_lb_server.py`.
- APFS copy-on-write safetensors patching & per-row EOS / `--raw` for `lora-train`: `finetune::save_patched_safetensors` now stages each touched source shard with an atomic `fclonefileat(..., CLONE_NOFOLLOW_ANY)` clone (`kernels::metal::sys::clone_file_exclusive`, ELOOP normalised to EEXIST so neither live nor dangling destination symlinks are followed) and writes only the modified tensor spans in 8 MiB `FileExt::write_all_at` chunks + `sync_all()`, promoting a `0o444` clone to `mode | 0o200` and opening `O_NOFOLLOW` without truncation; a silent streaming fallback (`<= 32 MiB` scratch, unchanged) runs only on `EPERM | EACCES | EXDEV | EINVAL | ENOTSUP | ENOSYS` (or `out_dir` `EPERM | EACCES`), while post-clone write/sync errors (incl. `ENOSPC`) fail and `StagedGuard` cleans up without falling back. `PatchedReport::bytes_written` is now the physical payload written (`sum(patched_tensor_bytes)` for CoW range-patched shards, full shard bytes for streaming fallback / `--copy-shards`). New `save_patched_safetensors_with_io` ([doc(hidden)] injection seam) and `CowStageOutcome` / `stage_cow_clone(_with)` staging API. `dpo::chat` gains `LoraRow`, `parse_lora_jsonl` (`{"prompt", "response", "append_eos"?: bool}`; non-boolean / missing-field / empty-file refusals pinned to 1-based line numbers) and `ChatDelimiters::encode_lora_row` (per-row `append_eos` overrides the default, fails closed on BPE prefix merges and zero target tokens). `rustymetal lora-train` gains `--raw` (no chat template: `ChatDelimiters::raw()`), `--no-append-eos`, and the per-row `"append_eos"` override; `--targets` / `--ia3` / `--save-merged` validation still runs before `--data` parsing ([lora.md](docs/lora.md), [CLI_REFERENCE.md](docs/CLI_REFERENCE.md) §2.2). Tests: `tests/gguf_mapped/patched_safetensors_cow.rs`, `tests/lora_extra/jsonl_eos.rs`, `dpo::chat` unit tests, `crates/metal/src/clonefile.rs`.
- DeepSeek-V3 / V4.1 slice 1a groundwork (`deepseek-v3` tokenizer + shared mHC / prefetch / architecture-dispatch splits):
  the GGUF `gpt2` pre-tokenizer `deepseek-v3` (`PRE_TYPE_DEEPSEEK3_LLM`: `\p{N}{1,3}` + CJK/kana pass + punct/ASCII or
  `[\p{L}\p{M}]+`, `ignore_merges = false`, no default BOS; `Pattern::DeepSeekV3`, `tokenizer/gguf_ref_ps_tables.rs`
  non-ASCII `[\p{P}\p{S}]` probe from the GGUF reference); shared `rustymetal::mhc` module (`sinkhorn_knopp`,
  `sinkhorn_knopp_with_eps`, `mhc_pre_mix`, `mhc_post_mix`; [FP_CONTRACT.md](docs/FP_CONTRACT.md) mHC entry);
  `gguf::prefetch` carving every `per_layer_token_embd.*` range out of `prefetch_weights`;
  `nn::arch_dispatch` (the `LlamaModel` cache/geometry/logit-post helpers and `dispatch_arch_hidden` moved out of
  `nn/model.rs`); zero-allocation raw-block `IQ4_NL` (18-byte) PLE decode plus `F8_E4M3` widening
  ([FP_CONTRACT_QWEN4.md](docs/FP_CONTRACT_QWEN4.md) §2); `preflight::estimate_weight_split` using header-only
  repacked Metal bytes (`IQ1_S`/`IQ1_M`/`IQ2_XXS` qs+meta footprint) with the PLE table split out; and `gguf_quantize`
  plan exclusions for mHC/Engram/indexer tensors (`hc_*_fn`/`_base`/`_scale`, `engram_gate`, `engram_kv_b`,
  `engram_hc_scale`, `indexer_compressor_ape`, `indexer.q_proj`, `indexer.k_proj`) with `attn_output_a.weight`
  categorised as `AttnOut` (K-mix still refuses `deepseek41`). Tests: `tests/gguf/gguf_tokenizer.rs`, `tests/memory_budgets/preflight.rs`,
  `tests/glm5/components.rs`, `gguf_quantize::tests`, `tokenizer::tests`.
- NVMe SSD PLE / Engram offload store (Slice 1; [FP_CONTRACT_SSD_OFFLOAD.md](docs/FP_CONTRACT_SSD_OFFLOAD.md), [CLI_REFERENCE.md](docs/CLI_REFERENCE.md) §1.1): `crates/rustymetal/src/ple_store/` (`mod.rs` header-only multi-table `PleTensorDescriptor` store, `shard_resolver.rs` `--ple`/`--shard`/`--engram` resolution and absent PLE-only split verification, `addressing.rs` `EngramContextCursor` + `AddressingScheme::{Direct1Gram, Qwen4Native, HashedNgram}`, `cache_2q.rs` active-dtype `PleRowCache2Q`, `prefetch.rs` 4-worker LBA-sorted `PlePrefetchPool`), wired onto the shared `ple.rs` (`StreamedPleStore`, `PleStepTicket`), `gguf.rs` (`Gguf::open_with_offload`, `Gguf::load_model_with_offload`), `preflight.rs` (`offload_memory`), and `offload/` (`OffloadOptions`, `OffloadMode`, `OffloadWeightFormat`, `offload::cli` shared flag parser). New flags on `generate`, `eval-ppl`, `serve` (single-model GGUF only) and `bench-decode`: `--offload auto|none|engram|moe|layer` (default `auto`; Slice 1 refused Rungs 2–3; the Slice 2 bullet above loads `--offload moe` and `--offload layer`), `--mem-budget-mib N`, `--moe-cache-mib N`, `--ple`/`--shard PATH` and `--engram PATH` (both repeatable). New type `GgmlType::F8_E4M3` (`ggml_type = 43`) with exhaustive OCP E4M3FN widening (`reference::fp::f8_e4m3_to_f32`), `FileImage::open_with_barriers`, `metal::file_nocache::set_file_nocache` (`F_NOCACHE` via `fcntl`), and `--no-ple` / `--ple-only` PLE/Engram partition export on `rustymetal hf-to-gguf` and `rustymetal quantize` (`PleExportMode`, `gguf_write::export_gguf_ple_split`, `gguf_quantize::plan_ple_only`). Tests: `tests/ple_store/core.rs`, `tests/ple_store/rework.rs`, `tests/offload/addressing_and_lookahead.rs`, `tests/offload/cli_refusals.rs`, `tests/alloc_counters/leaks.rs`.
- LFM2 Pythonic tool-call family (`ToolFamily::Lfm2`, `crates/rustymetal/src/serve/tools/lfm2.rs`): detects LFM2 from `<|tool_call_start|>` + `<|tool_call_end|>` or `<|tool_list_start|>` (registered in `IN_BAND_TOOL_TOKENS`), parses single and parallel `[fn(a="x", b=1, c=True, d=None)]` calls with Python literal values (single/double/triple-quoted strings with escapes, ints/floats, booleans/`None`, lists/tuples, dicts) and falls back malformed regions to plain content; inlines assistant `tool_calls` for LFM2 Jinja templates, round-trips `<|tool_list_start|>` / `<|tool_response_start|>` turns, and compiles strict/auto/named Pythonic GBNF grammars. Details: [SERVE_TOOLS.md](docs/SERVE_TOOLS.md), [FP_CONTRACT_LFM2.md](docs/FP_CONTRACT_LFM2.md) §2. Tests: `crates/rustymetal/tests/tools_and_templates/`.
- Router prefill scratch retention and opt-in prefill time budget: `alloc::PrefillScratchPin` suppresses `clear_prefill_scratch()` while pinned (the coordinator pins the resident exact-attention scratch across the decode pass while any model has prefill pending; `clear_cache()` / `set_max_cached_bytes(0)` force-clear it, and it is cleared on `!any_work` and in the shutdown epilogue). New router flag `--prefill-time-budget-ms MS` / JSON `prefill_time_budget_ms` (default off, `MS >= 1` else exit 2; refused in single-model mode and allowed alongside `--models-config`): active only while a sibling model has decode work, it caps the chunk at `floor(MS / ewma_ms_per_tok)` quantized down to the `[64, 128, 256, 512, 1024, 2048]` ladder (floor 64, cold-start 512) over the policy chunk; the per-model pace EWMA (`alpha = 0.25`) times `step_one_prefill` and counts only forward-evaluated prompt tokens. Details: [SERVE_ROUTER.md](docs/SERVE_ROUTER.md). Tests: `crates/rustymetal/tests/memory_budgets/prefill_scratch_contention.rs`, `alloc::pin_tests`.
- Batched (`B >= 2`) MTP verify for DeepSeek2 and Glm5Next (`deepseek2/batch_decode.rs`, `glm5/batch_decode.rs`, `glm5/mix.rs`, `serve/batch_step/mtp_heads.rs`): ragged batched verify forward in the serve decode chunk; Qwen4 keeps batched `propose_draft_batch` / `populate_state_only_batch`, DeepSeek2 and Glm5Next propose per slot (`propose_draft_with_grammar`, reading `--mtp-p-min`). Tests: `tests/deepseek2/batch.rs`, `tests/glm5/mtp.rs`.
- Fast-tier LFM2 / Nemotron-H decode fusions (Slice 1, `ExecMode::Fast` only; `ExecMode::Exact` and zero weight mutation untouched; contract [FP_CONTRACT_LFM2.md](docs/FP_CONTRACT_LFM2.md) §5): `Prim::FastLfm2ShortConv` (`t1_lfm2_shortconv_decode`, `msl/fast/shortconv_t1.metal`, `eval/fast_shortconv.rs`, `T == 1 && F32 && K >= 2`, packed `[B * K, D]` output with `0-ULP` bit-exact state shift and `bx = R(b * x)`), `Prim::FastMoeRouteV3TopK` + `Prim::FastMoeCombineSigmoid` (`t1_moe_route_v3_topk_<lt>` + `t1_moe_combine_sigmoid_<lt>_<dt>`, `msl/fast/moe_route_t1.metal`, `moe/fast_dispatch.rs`, shared `SparseMoe`: `n_group == 1 && sigmoid_routing && 1 <= top_k <= 16 && top_k <= E <= 512`, `precise::exp`, ascending-ID tie-break and output order, 32-lane XOR butterfly `sum_axes(-1)` tree, skipped `scale == 1.0`), and `Prim::FastAddRmsNorm` (`t1_attn_add_rms_norm_<dt>_<wt>`, `msl/fast/norm_t1.metal`, `eval/fast_norm.rs`, shared `nemotron_h/forward.rs` inter-block boundaries, `rows <= 16`, single `[2, rows, n]` output: plane `[0]` bit-exact `s = R(x + out)`, plane `[1]` `h` `<= 8 ULP` f32). All four prims are registered across `array/prim.rs`, `eval/{cpu,gpu,profile}.rs`, `grad.rs`, `fuse/codegen.rs` and `spillcheck.rs` (the new T1 decode kernels (1 `t1_lfm2_shortconv_decode`, 5 `t1_attn_add_rms_norm_*`, 3 `t1_moe_route_v3_topk_*`, 5 `t1_moe_combine_sigmoid_*`) report 0 spill and take the decode-kernel count to 580, 578 without simdgroup bf16); tolerance classes are `<= 4 ULP` (`ShortConv` conv output, `0-ULP` state), `<= 8 ULP` f32 / `3 * 2^-8` bf16 / `3 * 2^-11` f16 (`route_v3` + combine) and `<= 8 ULP` f32 / `3 * 2^-8` bf16 / `3 * 2^-11` f16 (`AddRmsNorm` `h`), all with `0-ULP` repeat-run GPU `to_bits()` determinism; tests in `crates/rustymetal/tests/lfm2/fast_decode.rs` and `fast_kernels.rs` (dispatch lock, forced-unfused fallback bit-identity, 16-bit dtype cells, 300-step teacher-forced KL band).
- Dense MLP width Delta-Ridge pruning (`rustymetal prune width-ridge`, Slice 3; [FP_CONTRACT_PRUNE.md](docs/FP_CONTRACT_PRUNE.md) §5, [CLI_REFERENCE.md](docs/CLI_REFERENCE.md) §8.4): `prune::width_ridge` ranks intermediate channels by T0 host `f64` diagonal output-energy saliency, accumulates strip-triangular T2 (`ExecMode::Exact`, `Prim::Matmul`) Gram and pruned-residual RHS over `B = 512` unpadded microbatches (preflight `S_strip ∈ {1024, 512, 256, 128, 64}`), solves scale-invariant Delta Ridge in-place with the zero-`unsafe` T0 `PackedTileCholesky` (`NB = 64`, `R_BLK = 32`, hoisted descending-TRSM `solve_rhs_rows_in_place_t0`), writes back with a single RNE `f64 -> f32` cast and `Dtype::store`, rolls a `BF16` `H_l` through each newly pruned MLP, and streams atomic GGUF or HF Safetensors (`BF16`/`F16`/`F32`, `W2.1` invalidation warning). Guards `E3.1–E3.15`: `new_d_ff % 256 == 0` (`--keep-d-ff` / `--prune-ratio`), `lambda_0 ∈ [0.01, 0.10]`, `2 * N_eff >= 5 * new_d_ff`, uniform dense MLP widths, `ExecMode::Exact` only; flags `--dry-run`, `--low-mem`, `--threads`, `--trace-peak-mem`, `--skip-preflight`, `--cpu`. New API: `rustymetal::prune_ridge` (`reference::cholesky`, zero-`unsafe` `#![forbid(unsafe_code)]`), re-exported as `PackedTileCholesky` / `accumulate_delta_ridge_microbatch_f32_to_f64`. Tests: `tests/prune/width_ridge.rs`, `tests/prune/ridge_cholesky.rs`, `reference::cholesky::tests`, CLI refusal checks in `tests/cli_suite/refusals.rs`; benchmark `examples/bench_prune_cholesky.rs`.
- REAP structural pruning (`rustymetal prune reap-collect` & `rustymetal prune reap-slice`, Slice 2; [FP_CONTRACT_PRUNE.md](docs/FP_CONTRACT_PRUNE.md), [CLI_REFERENCE.md](docs/CLI_REFERENCE.md) §8.3): `prune::reap` implements the `rustymetal.reap/1` JSON schema (`<= 1,048,576 B`, strict fail-closed validation) with `reap-mean` / `reap-mass` criteria and group-routed (`n_group > 1`) selection; `prune::reap_collect` forces `ExecMode::Exact` (refuses `Fast`, `E2.17`) with read-only MoE taps across `SparseMoe`, Gemma 4 `single_scale`, `inkling2_loop` pre-`ffn_norm` pass-norm, `nemotron_h` Latent-MoE, `gpt-oss`, and the Qwen4 / DeepSeek2 / GLM-5 MTP heads, accumulating per-expert firing counts and router-weighted norms in T0 host `f64` (`GPU == CPU` byte-identical JSON); `prune::reap_slice` is a zero-dequant raw-byte GGUF (`Gguf::tensor_slice` + `GgufWriter::write_tensor_slices`, preserving `general.alignment`) and HF Safetensors (`safetensors_stream`) expert slicer with `--criterion`, `--keep-experts`, `--top-k` overrides and the `W2.1` imatrix invalidation warning. `GgufWriter::write_tensor_slices`, `Gguf::tensor_slice` and `write_safetensors_sliced_shard` are new; CLI flags in [CLI_REFERENCE.md](docs/CLI_REFERENCE.md) §8.3. Tests: `tests/prune/reap.rs`, `tests/prune/reap_edge.rs`, `tests/cli_suite/refusals.rs`.
- Fast-tier Gemma 4 decode (Slice 1, `ExecMode::Fast` only; `ExecMode::Exact` and zero weight mutation untouched): a pair-interleaved Q4_0 MoE decode kernel (`t1_moe_gguf_q40_{qmv,act}_nr2_sg{2,4}_<dt>`, `msl/fast/moe_q40_t1.metal`, `moe/fast_dispatch.rs`, chosen for Q4_0 unbucketed `rows < 32`, `K % 32 == 0`, `aux <= 1` and contiguous activation rows aligned to four elements; one lane per 32-element block with the non-cancelling `(q - 8)` order), fused MoE down-scale + combine + post-FFN RMSNorm (`Prim::FastMoeCombineRmsNorm`, `t1_moe_combine_rms_norm_<dt>_<wt>`, 1024-thread group per row, `e >= E` canonical quiet-NaN propagation), and fused Gemma 4 post-attention residual + shared-`u` pre-norms (`Prim::FastGemma4PostAttnNorms`, `t1_gemma4_post_attn_norms_<dt>_<wt>`, one 1024-thread group per row emitting packed `[r_in (F32) | u | h_mlp | h2]` with `inv_sqrt_d * router_scale` on the fly) — the last two in `msl/fast/norm_t1.metal` + `eval/fast_norm.rs`. `FastNormAddNorm` stays at `FAST_NORM_PAIR_MAX_ROWS` (16). The three Gemma 4 fused norms (`FastMoeCombineRmsNorm`, `FastGemma4PostAttnNorms`, `FastGemma4PostFfnNorms`) run on GPU for `D <= 4096` and up to `FAST_GEMMA4_NORM_MAX_ROWS` (4096) rows (the post-attention op also needs equal eps across its three norms); they run in single-slot and batched (`gemma4/batch_decode.rs`) Gemma 4 forward; profile labels are `t1_moe_gguf_q40_{qmv,act}`, `t1_moe_combine_rms_norm`, `t1_gemma4_post_attn_norms`. `spillcheck` lists the new pipelines (566 decode kernels, 564 without simdgroup bf16 at that commit; 580 / 578 after the LFM2 Fast decode fusions below); tests in `crates/rustymetal/tests/gemma4_fast/s1_decode.rs` (dispatch lock, `<= 3` ULP parity, massive-activation non-cancellation, `e >= E` NaN, silent fallbacks).
- Structural pruning & text-only HF -> GGUF export (`rustymetal prune strip-vision`, `rustymetal hf-to-gguf --text-only`): zero-copy streaming Safetensors reader/writer (`crates/rustymetal/src/prune/safetensors_stream.rs`, read-only `FileImage::slice` views into `ReplacingFile` `.partial` shards, zero FP arithmetic, zero Metal allocations, per-tensor `FileImage::release`, canonical SIGBUS input-as-output guard) and shared multimodal stripping (`crates/rustymetal/src/prune/strip_vision.rs`: protected-first PLE enforcement `E1.4`, exact 14-prefix multimodal skip list plus `.rotary_emb.inv_freq`, 4-form `language_model` unwrapping, duplicate-name collision refusal `E1.9`, residual multimodal-prefix refusal `E1.10`, `config.json` `text_config` promotion preserving `tie_word_embeddings`, pruned `model.safetensors.index.json`, shards-then-sidecars-then-index/config commit order). `ConvertOptions.text_only` is wired through `hf_to_gguf` and `mistral4`. CLI: `rustymetal prune strip-vision --input <hf-dir> --output <out-dir>` and `rustymetal hf-to-gguf --input <hf-dir> --output <out.gguf> [--outtype f16|bf16|f32] [--text-only] [--name NAME] [--pre ...]` ([CLI_REFERENCE.md](docs/CLI_REFERENCE.md) §8). Tests: `tests/prune/strip.rs`, `tests/cli_suite/refusals.rs`.
- Streaming CoW safetensors export & `edits.json` v2 replay: `rustymetal::finetune::save_patched_safetensors` (`PatchTensor`, `PatchSource::{Whole, Slice}`, `PatchOpts { copy_shards }`, `PatchedReport { shards_rewritten, shards_linked, bytes_written }`) rewrites only modified shards via an APFS `fclonefileat(..., CLONE_NOFOLLOW_ANY)` clone + 8 MiB `write_all_at` range patch of the modified tensor spans (silently falling back to `<= 32 MiB` streaming writer scratch buffers — 8 MiB chunk buffer + 1 MiB `BufWriter` — only on `EPERM | EACCES | EXDEV | EINVAL | ENOTSUP | ENOSYS`; zero `Weights::open_dir`, `--no-mmap` safe; total process RSS also includes resident pages of the patched tensors, and live `MAP_PRIVATE` edited storage is never discarded with `madvise(MADV_DONTNEED)`), symlinks (or stream-copies under `--copy-shards`) untouched shards, and commits via `O_NOFOLLOW` temp names + `StagedGuard` + `rename(2)`. `edits.json` is now `schema_version: 2` with an ordered `ops[]` log of exact IEEE-754 `u32` bit fields (`dir_f32_bits`, `u_f32_bits`, `v_f32_bits`, `alpha_bits`, `scale_bits`), replayed bit-exactly by new `rustymetal wsp apply-edits --model <src> --edits <edits.json> --out <dir> [--copy-shards] [--low-mem] [--cpu]`; `rustymetal wsp auto-deloop` gained `--save-checkpoint <dir>` and `--copy-shards`. Gemma 4 `down_exps_scale` is evaluated eagerly on load; Gemma 4 same-dtype `lora-merge` patched export is supported ([CLI_WSP.md](docs/CLI_WSP.md) §1-2). Tests: `tests/gguf_mapped/patched_safetensors_export.rs`, `tests/wsp_core/edits_replay.rs`, `tests/gemma4/safetensors.rs`.
- Paged KV pool library primitive (`kvcache::PagedKvPool`, `KV_BLOCK_SIZE = 256`; `kvcache::PagedSeq` / alias `SeqBlocks`, `kvcache::BlockAllocator`, `kvcache::PagedWriteTx`; `Prim::KvAttentionPaged` and the `kv_paged_*` kernels in `kvcache.metal`; contract [fp-contract/kvcache.md](docs/fp-contract/kvcache.md)). Fixed-size physical blocks `[num_blocks, Hkv, block_size, D]` per layer with refcounted Copy-on-Write `fork` / `fork_prefix` / `truncate` and RAII `Drop` that returns every block to the free list; `begin_append` → `write_layer` → `commit` is a two-phase in-place transaction (`Prim::PagedKvCopyBlock` / `Prim::PagedKvWrite`, no full-pool copy) that refuses while external references to `k_pool` / `v_pool` are live and rolls back on drop or allocation fault. `try_attention_layer` / `try_attention_layer_batch` (`AttnImpl::Exact` only, no silent fallback to `gather_layer`) read through the block table and, in full unquantised mode, are 0-ULP `GPU == CPU == contiguous try_kv_attention` across dtypes, permuted block IDs, CoW forks, and ragged batched decode (`B >= 1`). `check_eligible` / `check_cache_eligible` / `for_model` accept full-mode unquantised KV and full-mode `Tq4` / `TqK8V4`. Windowed TQ4 returns `ERR_SWA_WINDOW_SHIFT`. Affine quantisation, a window, sinks, recurrent state, and non-full models (sliding window, per-layer attention, gpt-oss, Gemma 4, Muse, DeepSeek2, Nanbeige, chunked Llama 4, populated `mla_kv`) still fail closed (`"paged_kv: only full-mode non-quantised KV is supported"` or `"paged_kv: model has recurrent state; paged KV is not supported"`). `gather_layer` dequantises Q8 and inverse-rotates TQ4 (0-ULP against that definition, not against the pre-quant tensor). The 0-ULP attention claim stays the full unquantised mode. Tests: `crates/rustymetal/tests/kvcache/paged_batch_decode/` (`paged_kv_core.rs`, `mod.rs`), `kvcache::pool` unit tests. `serve` does not use it yet ([ROADMAP.md](docs/ROADMAP.md) Plan E).
- Contrastive-span WSP editing & seed/scale CAPI primitives (Slice B): `rustymetal wsp edit --model <dir> --contrastive-spans <spans.jsonl>` runs the general non-loop pipeline (labeled span mining → optional `--protect-spans` protected FFN direction seed → chunked pre-MLP / MLP-activation probes → MGS basis projection → T0 `f64` differential locate → transactional `WeightEditSession` sweep under T0 KL / NLL / PPL / router guards → `edits.json` `schema_version: 2` → optional `--save-checkpoint` / `--copy-shards`). Spans JSONL is `{"prompt_tokens":[u32],"neg_span":[s,e],"pos_span":[s,e]}` per line, validated line-by-line by `wsp::miner::parse_contrastive_spans_jsonl` (errors name flag, path and 1-based line; missing flags / malformed JSONL / bad option values exit 2 pre-load); `wsp::miner::mine_labeled_contrastive_spans` turns records into bounded `ContrastiveSpans` with the 256K-safe query sampler. `WeightEditSession::seed_protected_ffn_direction` now enforces `d_raw.len() == hidden_size` before basis checks and records seeded layers in `SnapshotFrame::protected_dirs_pushed` for strict LIFO rollback/commit/session_free unwind (MGS / fingerprint helpers split into `wsp/session_basis.rs`). New C11/Python primitives: `rx_wsp_seed_protected_direction(handle, layer, target_kind, dir_f64, dir_len)` (0 forward budget, 0 epoch bump, fail-closed `RX_WSP_TARGET_DENSE_MLP`) and `rx_wsp_scale_expert_scalar(handle, layer, expert, scale)` (single Gemma 4 `router.per_expert_scale[expert]`, raw-bit no-op at `1.0f`, uniform scaling refused, epoch bump, 0 budget), with `WeightEditSession.seed_protected_direction` / `.scale_expert_scalar` in the Python package (`WspSession` alias). Tests: `crates/rustymetal/tests/wsp_core/edit_cli.rs` (guard, LIFO rollback, verbatim JSONL refusals, end-to-end dense + Gemma 4 0-ULP replay), `crates/capi/src/wsp.rs` (Rust parity, epoch, poison recovery), `crates/capi/tests/c/wsp_session.c`, `crates/capi/tests/py/wsp_session.py`. Details: [CLI_WSP.md](docs/CLI_WSP.md) §2, §5.
- Weight-space patching CLI & harness (wsp-harness): new `rustymetal wsp` subcommand with two modes, documented in [CLI_WSP.md](docs/CLI_WSP.md).
  `rustymetal wsp auto-deloop --model <dir> --prompts <file> --budget <10|25|50>` runs greedy rollouts → n-gram loop detection → forward-only differential localization → an alpha-swept `WeightEditSession` candidate edit → T0 guards, all within the hard forward-pass budget, and writes `<out>/edits.json` (no weight tensors). Dense `F32`/`F16`/`BF16` safetensors (Dense, `FeedForward::Moe`, Gemma 4 Dense + Parallel MoE) or, after the Inkling 2 bullet above, a single-file mixed-float `.gguf`. Quantised safetensors, attached LoRA, and unsupported architectures are refused pre-load. Options: `--top-cols` (64, or 24 on Inkling 2 attention), `--max-kl` (0.08), `--edit-kind project|scale`, `--target dense|attention|moe|auto`, `--layer-chunk` (2), `--corpus`, `--max-new-tokens` (128), `--seed` (0), `--out` (`.`), `--cpu`. Invalid flag values (`--budget` other than 10/25/50, `--top-cols 0`, non-finite or negative `--max-kl`, unknown `--edit-kind` / `--target`, `--layer-chunk 0`, empty prompts file) are refused before any model load (`exit(2)`).
  `rustymetal wsp verify-quant --base-bf16 <dir> --edited-bf16 <dir> --edits <edits.json> --base-gguf <file> --edited-gguf <file>` is a streaming T0 `f64` Edit-Delta SNR and delta-cosine verifier for post-edit GGUF exports: it reads only the `unique_edited` columns from safetensors and single quantised blocks from the GGUF via the unified 3D byte-stride offset, and prints JSON with `column_count`, `min_snr_delta_db`, `median_snr_delta_db`, `p05_snr_delta_db`, `min_delta_cosine`, `median_delta_cosine`, `outlier_flagged` and `passed` (`median_snr_delta_db >= 15`, no outlier, `median_delta_cosine >= 0.97`).
  C11/Python: `crates/capi` exports the `rx_wsp_*` `WeightEditSession` ABI (`rx_wsp_session_handle`, versioned `rx_wsp_edit_opts_t`, `RX_ERR_BUDGET_EXCEEDED = 7`, `rx_wsp_session_{new,free}`, `rx_wsp_{snapshot,rollback,commit,forwards_remaining}`, `rx_wsp_locate_{down_proj_columns,attention_heads,moe_expert_columns}`, `rx_wsp_apply_{project_columns,scale_columns,scale_attention_head,project_expert_columns,scale_expert_columns}`, `rx_wsp_generate_greedy`, `rx_wsp_export_edits_json`; zero gradient/backward/VJP/optimizer symbols), one active session per model, strict lock hierarchy, pre-dispatch forward-budget enforcement, KV-cache epoch invalidation on apply/rollback/free, and poison-safe auto-rollback of open `rx_wsp_snapshot` frames on `rx_wsp_session_free`. Python: `rx.WeightEditSession(model, max_forwards=...)` with `forwards_remaining`, `snapshot()`, `locate_*()`, `apply_*()`, `rollback()`, `commit()`, `generate_greedy()`, `edits_json()`. A closed-slot race guard adds `RX_ERR_INVALID_HANDLE` on a session slot closed concurrently. Tests: `crates/rustymetal/tests/wsp_core/harness.rs`, `crates/rustymetal/tests/wsp_session_and_probes/real.rs`, `crates/rustymetal/tests/cli_suite/refusals.rs`, `crates/capi/src/tests_wsp.rs`, `crates/capi/tests/abi/wsp.rs`, `crates/capi/tests/c/wsp_session.c`, `crates/capi/tests/py/wsp_session.py`; contract [FP_CONTRACT_WSP.md](docs/FP_CONTRACT_WSP.md).
- Activation checkpointing for LoRA/DPO training: `LlamaModel::checkpoint_every` (`0` = off, default; `1`/`N` = recompute every `N` decoder layers in backward) is read by the Gemma 4, Muse-Glimmer and generic decoder loops, active only while reverse-mode tracing with an installed model-owned adapter and no KV cache. New CLI flags on `lora-train` and `dpo-train`: `--checkpoint-every N` (non-negative integer, default `0`), `--grad-checkpoint` (requests `1`), and `--low-mem` (now also implies `checkpoint_every = 1`); an explicit `--checkpoint-every N` (including `0`) always wins. The training preflight Phase B uses the resolved interval in `estimate_memory_for`. Loss and gradients are 0-ULP bit-identical to `checkpoint_every = 0` (reversed eval-root order frees each layer's replay before the next), and both CLIs' informational `estimate_memory` calls take the resolved interval. Also new: the query-row chunked exact `Prim::Attention` VJP (`ATTN_BWD_CHUNK_ROWS = 256`), the explicit `geglu` custom VJP (`gemma4::geglu`), the sequential DPO pair backward (`dpo::loss::pair_nll_sums`; with `checkpoint_every > 0`, `DpoTrainer::eval_batch_grad` runs forward-only NLLs then sequential chosen/rejected VJPs so the two sequences' checkpoint graphs are never live together; 0-ULP vs the joint trace, including SimPO and ORPO), and the `4x1` vs `1x4` gradient-accumulation band. Details: [FP_CONTRACT_GRAD_CHECKPOINT.md](docs/FP_CONTRACT_GRAD_CHECKPOINT.md).
- Transactional weight-edit sessions: `rustymetal::wsp::WeightEditSession` (`snapshot` / `apply` / `commit` / `rollback`, `applied_edits`, `edits_json`), `wsp::ops::EditOp` rounding, T0 `f64` differential locators (`wsp::locate`), and the zero-`unsafe` `copy_into` slice edits (`wsp::mutate`). `apply` pre-validates every target before mutating and `rollback` restores the model atomically, unwinding committed basis vectors in strict LIFO order. Details: [FP_CONTRACT_WSP.md](docs/FP_CONTRACT_WSP.md) §8.
- KV-cache shrinking: `KvCache::shrink_to_fit()` / `KvCache::shrink_to(rows)` copy the live rows `0 .. keep` layer-by-layer via the bit-carrier `take_rows` into standalone stores and release the replaced pre-shrink buffers past the `POOL` directly back to Metal (so freed bytes leave the process, not `alloc::cached_bytes()`), returning the net bytes released; `kvcache::shrink_estimate` / `kvcache::shrink_peak_bytes` predict the transient peak. MLA latent caches (`mla_kv`) fail closed with `Error::Unsupported`; linear-attention, Qwen4 QSA/MTP and Inkling 2 conv stores are untouched. Documented in [inference.md](docs/inference.md) and [fp-contract/kvcache.md](docs/fp-contract/kvcache.md).
- `spillcheck` (`cargo run --release -p kernels --bin spillcheck`): compiles every T1 decode kernel with `CompileOptions::fast_t1()`, creates its pipeline with non-null reflection, reads `usageFlags` bits 0/4 (`kernelRegisterSpill` / `kernelThreadInvariantRegisterSpill`) via the new `SpillFlags` and `Device::compute_pipeline_spill_flags`, prints one line per kernel, and exits 0 iff no kernel reports a spill bit (1 if any does, 2 on a tool error).
- Gemma 4 from Hugging Face BF16 safetensors (`model_type = "gemma4"` / `"gemma4_text"`, multi-shard `model.safetensors.index.json`): a new loader (`gemma4/safetensors.rs`) reads every tensor through the mapped windows as a zero-copy view, with per-layer SWA / global `k_eq_v` geometry and RoPE, the parallel Dense + MoE branch (strided zero-copy `experts.gate_up_proj` views), and fail-closed refusals for unsupported configs/tensors (`attention_bias`, non-`gelu_pytorch_tanh` activation, quantised tensors, ...). PLE and KV-sharing checkpoints (`E4B` / `E2B`) are now supported — see the Gemma 4 PLE / KV-sharing bullet under "Added (models)" ([FP_CONTRACT_GEMMA4.md](docs/FP_CONTRACT_GEMMA4.md) §2.1, §3.5). Mapped dense `Projections` stay `Separate` instead of being fused into an anonymous copy, and dense BF16 Gemma 4 models are accepted by `lora-merge` / `merge_attached` / safetensors export (BF16 tolerance, not 0-ULP; [FP_CONTRACT_GEMMA4.md](docs/FP_CONTRACT_GEMMA4.md) §2.4, [FP_CONTRACT_LORA_MERGE.md](docs/FP_CONTRACT_LORA_MERGE.md) §3). `SafeTensors::open` prints a `warning: ... not mapped ... copied into anonymous memory` line to stderr when a file cannot be mapped.
- `rustymetal serve --mtp-min-accept P` / `rustymetal generate --mtp-min-accept P` (default `0.12`, `mtp::DEFAULT_MTP_MIN_ACCEPT`; per-model `mtp_min_accept` in `--models-config`, `[0, 1]` validated at startup, refused on the CLI under `--models-config`): the rolling-EMA acceptance-rate threshold below which adaptive single-slot MTP depth backs off to periodic one-token re-probing (`mtp::adaptive_single_mtp_k_with_min_accept`, wired from `ServeConfig::mtp_min_accept` through `EngineCtx` into `step_slot` and the verify step; strict `<`, a rate equal to `P` keeps drafting, a NaN rate or threshold fails closed to the backoff). The default reproduces the earlier fixed `0.12` ladder. Prometheus `/metrics` gains `rustymetal:mtp_avg_accept_len` (`1 + accepted / draft_steps`, `0` before any MTP steps) and the per-model router gauge `rustymetal:model_mtp_avg_accept_len{model="..."}` (`serve/metrics.rs`). Documented in [SERVE_REFERENCE.md](docs/SERVE_REFERENCE.md#speculative-decoding), [SERVE_ROUTER.md](docs/SERVE_ROUTER.md), [inference.md](docs/inference.md#multi-token-prediction-mtp-speculative-decoding), [CLI_REFERENCE.md](docs/CLI_REFERENCE.md). Tests: `crates/rustymetal/tests/cli_suite/mtp_policy_cli.rs`, `mtp::policy` unit tests, `serve::metrics` unit tests.
- `rustymetal serve --mtp-p-min P` (default `0.0`, off; per-model `mtp_draft_p_min` in `--models-config`, `[0, 1]` validated at startup): stops an MTP draft before appending a logit-backed draft token whose raw pre-mask top-1 probability (`exp(max(x) - logsumexp(x))`, `mtp::draft_top_prob`) is below `P` — strict `<`, so a token equal to `P` stays; grammar-forced tokens have no logits and stay; `0.0` skips the probability path so drafts are unchanged. Single-slot MTP path for the Qwen4, DeepSeek2 and GLM-5 heads (`mtp::pick_draft_token_with_arrays` → `below_mtp_p_min`); the batched Qwen4 `B >= 2` path (`propose_draft_batch`) does not read it. Documented in [SERVE_REFERENCE.md](docs/SERVE_REFERENCE.md#speculative-decoding), [SERVE_ROUTER.md](docs/SERVE_ROUTER.md), [inference.md](docs/inference.md#multi-token-prediction-mtp-speculative-decoding).
- Training peak-memory preflight (`rustymetal::preflight`, zero-subprocess FFI probes in `crates/metal` (`sys::{sysctl_u64, vm_statistics, peer_memory_hogs}` + `Device::current_allocated_size`)): `lora-train` and `dpo-train` check Phase A (header/metadata weight bytes × page/mmap multiplier + Metal pool cap) before loading weights and Phase B (`estimate_memory()`, now backward-aware with `checkpoint_every: usize` and `estimate_memory_for(..., TrainShape)` — activation-checkpoint bounds, AdamW `20 × trainable_params`, chunked-logit `128 × vocab × 20` bytes, `alloc::max_cached_bytes()`, and a 2× weight multiplier for `--no-mmap`/non-16 KiB pages) after loading. Verdicts are Refuse/Warn/Pass against the effective Metal wired limit (`iogpu.wired_limit_mb` or `recommendedMaxWorkingSetSize`) and host RAM/reclaimable memory, with deterministic stderr diagnostics, a fix suggestion (`sudo sysctl iogpu.wired_limit_mb=86016` on a 96 GiB Mac), and the pinned peer-scan EPERM note. New flags: `--skip-preflight` (override a refusal and continue), `--preflight-only` (print the report and exit, `--out` optional), `--trace-peak-mem` (100 ms Metal allocation + `vm_statistics` sampler printing `preflight: peak-mem trace: ...` after step 0); `--cpu` checks host limits only and `--help` never probes. API: `preflight::{assess, render, render_preflight_only, override_line, probe, probe_cpu, Need, Facts, Report, Level, PeakMemTracer, estimate_weight_bytes}`.
- Weight-space patching (WSP) primitives as a library module, `rustymetal::wsp` (`crates/rustymetal/src/wsp/`): a pure-Rust CPU path using the owned `reference::rope::{exp_f64, ln_f64}` and `reference::ops::sqrt_f64` and fixed ascending index accumulation (zero platform libm; tests in `tests/wsp_core/loop_detect.rs`). `loop_detect::detect_loop` finds the earliest consecutive n-gram repetition loop (`LoopConfig { min_period: 1, max_period: 64, min_repeats: 3 }`; a fixed `(4, 4, 3)` config is bool-equivalent to `abliterate::verify::has_repetition_loop`, and `hit_token_limit` is a separate soft signal). `miner::mine_contrastive_spans` mines loop-onset vs. clean spans with bounded, deterministic per-rollout query positions (`MineConfig` defaults: `min_span_tokens` 4, `max_clean_spans` 64, `max_queries_per_span` 8, `max_query_positions` 64, `include_clean_prefixes` false; an empty contrast class is refused with `miner::EMPTY_CONTRAST_CLASS_ERR`). `guards` holds the T0 acceptance checks and their defaults (`DEFAULT_MAX_KL` 0.08, `DEFAULT_MAX_PPL_REL_CHANGE` 0.01, `DEFAULT_MAX_NLL_DRIFT` 0.35, `DEFAULT_MIN_ROUTER_JACCARD` 0.80, `DEFAULT_MAX_ROUTER_TV` 0.10, `DEFAULT_MAX_ROUTER_D_JS_NATS` 0.015): `kl_divergence_logits_t0`, `check_kl_guard_t0`, `ppl_from_mean_nll_t0`, `check_ppl_guard_t0`, `check_loop_rate_guard`, `base_nll_drift_t0` / `base_nll_drift_from_slices_t0`, `moe_router_drift_t0` (top-k Jaccard, TV, Jensen-Shannon divergence in nats), `ppl_chunk_forward_count`, `GuardForwardCost` and `evaluate_guards` (accepts iff every provided guard passed). Its `f64` guards are T0 host code (owned transcendentals, fixed accumulation order); there is no `reference` twin. The WSP probe contract is [FP_CONTRACT_WSP.md](docs/FP_CONTRACT_WSP.md). The `rustymetal wsp` CLI and the C11/Python `WeightEditSession` harness landed later, above.
- WSP Exact-tier probes (`rustymetal::steer`, `crates/rustymetal/src/steer/probes.rs`, `docs/FP_CONTRACT_WSP.md`): `LlamaModel::attention_weights_at` (post-softmax `[H, Q, T_k]` weights with 256-aligned SWA key slicing, `AttentionWeightsTap { layer, head_dim, num_kv_heads, key_offset, weights }`, `None` at `Mixer::Linear` layers, per-layer `ATTN_PROBE_MAX_BYTES` 512 MiB cap) and `LlamaModel::mlp_activations_at` (pre-`down` / pre-`down_exps` activations as `MlpActivationKind::{Dense, Moe, Gemma4Parallel}`, optional `token_positions` gather). Both force `MatmulImpl::Exact` / `AttnImpl::Exact` independent of `exec_mode`, stream in `O(L)` compute via `max_layers_per_pass` (0-ULP identical for any `>= 1`), early-exit right after the last tapped layer, and refuse fail-closed (`Error::Unsupported` on `check_tappable()` architectures, `llama4`, `gpt_oss`, `muse`, and Gemma 4 image inputs; `Error::InvalidArgument` on empty tokens, `max_layers_per_pass == 0`, out-of-range layers, empty/unsorted/duplicate/out-of-range positions, or the attention cap). Gemma 4 attention/MLP probing uses `gemma4::probes`. `LlamaModel::pre_mlp_states_at` is now `pub` and supported on Gemma 4 (previously refused with `Error::Unsupported`; `muse` and `gpt_oss` stay refused): it returns `h_mlp = post_attn_norm(u)` and forces the non-fused Exact path. `Gemma4MoeBranch::route_tokens` computes top-k routing from the post-attention residual `u` (not `h_mlp`). Tests: `tests/wsp_session_and_probes/probes/`.
- Cross-encoder reranking on the encoder server: `POST /v1/rerank` (`/rerank`) for BERT and RoBERTa / XLM-R checkpoints,
  with `Tokenizer::encode_pair` (`BertProcessing`, `RobertaProcessing`, `TemplateProcessing` pairs with type ids; GGUF
  `bert` / `roberta` architectures) and a one-label `ClassHead` on `BertModel` (`pooler.dense → tanh → classifier`, or
  `classifier.dense → tanh → classifier.out_proj`), scored as sigmoid of the one logit with one `forward_with_types` per
  `(query, document)` pair. `relevance_score` stays in `[0, 1]`; a non-empty `instruction`, a checkpoint with no
  one-label head, and Gemma or T5 answer `400`. The decoder `/v1/rerank` path is unchanged. GGUF `cls` / `cls.output`
  load as the head (`{arch}.classifier.output_labels` gives `num_labels`). Details: [SERVE_REFERENCE.md](docs/SERVE_REFERENCE.md#encoder-models).
- HF → GGUF export for bidirectional encoders and the SentenceTransformers layout (`hf_to_gguf/{encoder,encoder_st,encoder_tensors}.rs`, `tests/hf_convert/hf_to_gguf_encoder.rs`): `hf_to_gguf` now converts `bert`, `roberta` (also `xlm-roberta` / `camembert`), `nomic-bert`, `t5encoder` and `gemma-embedding` checkpoints (GGUF `general.architecture`: `bert`, `roberta`, `nomic-bert`, `t5encoder`, `gemma-embedding`) from `architectures[0]` or a `model_type` fallback through the inverse of the `bert`/`t5`/`gemma-embed` tensor maps (`token_embd`, `token_embd_norm`, `position_embd`, `token_types`, `blk.N.*`, `enc.blk.N.*`, `enc.output_norm`), with config-checked shapes, duplicate/missing-tensor refusals and `embeddings.position_ids` / `.rotary_emb.inv_freq` / BERT-RoBERTa `pooler.dense.*` skipped. `gemma-embedding` RMSNorms (the 7 per-layer and root norms) are stored pre-shifted `f32(w) + 1.0` as `F32` (`TensorSource::ZeroCentredNorm`). SentenceTransformers directories (`modules.json` with `Transformer`/`Pooling`/`Normalize`/`Dense`, `1_Pooling/config.json`, `2_Dense`..`4_Dense`, at most three Dense layers) contribute `dense_2..4.{weight,bias}`, `{arch}.pooling_type` (0 none, 1 mean, 2 cls, 3 last) and `{arch}.normalize_by_default`, and their JSON/safetensors files join `input_files` (SIGBUS input-as-output guard) and `lossless_outtype`. Refused fail-closed: `modernbert`, `neobert`, `eurobert`, `jina-bert-v2`, rerankers (`*ForSequenceClassification`, `sbert_ce_default_activation_function`), causal `gemma3_text`, `quantization_config`/`text_config`/`vision_config` checkpoints, `modules.json` on decoder checkpoints, `embedding_config.json`, non-`Identity` Dense activations, T5 pooling other than Mean. Tokenizers: Unigram writes `padding_token_id`/`seperator_token_id`/`mask_token_id` (and control type) from `tokenizer_config.json`/`config.json`, and the BPE path allows `cls_token`/`sep_token`/`BertProcessing`/`RobertaProcessing` for encoders only. Details: [QUANTIZE_SAFETENSORS.md](docs/QUANTIZE_SAFETENSORS.md), [CLI_REFERENCE.md](docs/CLI_REFERENCE.md) §8.1.
- HF → GGUF tokenizer metadata for WordPiece and Unigram `tokenizer.json` (`hf_to_gguf::tokenizer_gguf_metadata`, also used by `convert_hf_dir` for its supported architectures): `hf_to_gguf` dispatches on `model.type`; BPE keeps the gpt2 path and pre-tokenizer fingerprint, WordPiece writes GGUF `"bert"`/`"wpm"` (`▁` phantom-space pieces, `##` continuations rewritten) and Unigram writes GGUF `"t5"` (scores, precompiled charsmap, space flags), round-tripping through `Tokenizer::from_gguf`. Settings the GGUF loaders cannot match are refused: WordPiece null/NFC normalizers, `clean_text=false`/`handle_chinese_chars=false`, non-punctuation pre-tokenizers; Unigram `byte_fallback`, NFC/NFD/NFKC/NFKD/Strip/Prepend normalizers, non-space-collapse `Replace`, other pre-tokenizers; tokenizer models outside BPE/WordPiece/Unigram. Encoder exports now carry those tokenizers alongside their tensors (see the encoder export bullet above); a sentencepiece `tokenizer.model` beside a BPE `tokenizer.json` is still refused.
- Dual-lane blocking HTTP ingress across single-model, multi-model router, and bidirectional encoder servers (`serve/ingress.rs`): a dedicated control lane keeps `/health`, `/metrics`, `/v1/models`, `/slots`, and router lifecycle endpoints responsive behind saturated SSE streams; generation workers size to `total_slots + max_queue_depth` (lifting the 32-worker cap) with endpoint-native `429 Too Many Requests` + `Retry-After: 1` backpressure; blocking `listener.accept()` with loopback-safe shutdown wakeup replaces the 5 ms poll; whole-request `408 Request Timeout` read deadlines guard headers and body.
- T1 Fast-tier flash prefill support for symmetric `AttnMask::BidirectionalWindow` (`|i - j| <= half_window`, tile-skipping on both sides) across `D ∈ {64, 128, 256, 512}` (`flash_attn_t1.metal`, `flash_attn_wide_t1.metal`), with `ExecMode::Fast` encoder attention routed to it for ModernBERT and EmbeddingGemma (`ExecMode::Exact` stays on the T2 0-ULP path).
- GGUF quant types `NVFP4` (ggml type 40: UE4M3 scale per 16 weights, E2M1 nibbles; the file's F32 `<name>.scale` tensor
  is folded into the planes at load, `.input_scale` is not needed without activation quantisation), `Q1_0` (41),
  `Q2_0` (42) and `PTQ1_0` (143, ternary, group 128): CPU reference, exact GPU kernels (0 ULP against it and against
  ggml 1.3.0's `dequantize_row_*` hashes), `ExecMode::Fast` fused GEMM, decode matvec and MoE kernels, and encoders
  that match ggml's `quantize_*` byte for byte (`rustymetal quantize --tensor-type` takes `Q1_0`, `Q2_0` and `PTQ1_0`;
  `NVFP4` is refused there because a written file would lack the `.scale` tensors). `Q1_0` is stored as 2-bit codes in
  memory. See [QUANT_LAYOUT.md](docs/QUANT_LAYOUT.md).

### Changed

- `rustymetal serve` chat (`POST /v1/chat/completions`, `POST /v1/messages`, `POST /v1/responses`, `POST /api/chat`) no longer leaves an omitted sampler field at the greedy engine default. Omitted fields now follow the five-layer stack above. An explicit `temperature` of `0` (including `-0`), and the raw endpoints `POST /v1/completions` and `POST /api/generate`, still use the request over `SamplerChainParams::default()` and ignore server, file, and architecture presets. `GET /props` adds `default_generation_settings.n_predict`, `default_generation_settings.params`, and `sampling_defaults` (`arch`, `arch_defaults_enabled`, `source`, `thinking`, `non_thinking`) next to the existing `n_ctx`, `total_slots`, `model_alias`, and `exec_mode`. Floats are Rust's shortest round-trip, and a signed zero is printed as `0`.
- Fast rel-sink decode (`Tq <= 4`, `D` 64 / 128 / 256) is dual-path (`eval/fast_rel_sink.rs` `choose_rel_sink_decode_plan`, `REL_DECODE_GROUPED_MIN_TGS = 256`; [FP_CONTRACT_INKLING2.md](docs/FP_CONTRACT_INKLING2.md)). Head-grouped `t1_attn_rel_sink_decode_d{D}_{dt}` runs when `g_ratio > 1` and `groups * grouped_splits >= 256`. Otherwise, including `g_ratio == 1`, row-granular `t1_attn_rel_sink_decode_row_d{D}_{dt}` runs (`G_BLK = 1`, 128 threads, `row_splits = (vis / 64).clamp(1, 1024.div_ceil(rows.max(1)).clamp(2, 32))`). Both write the same partials and use the existing `_reduce`. The `spillcheck` decode set is 595 kernels (593 without simdgroup bf16), 33 of them named `t1_attn_rel_sink_decode*`. Repeat-run GPU `to_bits()` matches; Fast vs T2 `check_close` stays f32 `3e-3`, f16 `4e-3`, bf16 `2e-2`. Tests: `t1_rel_sink_decode_row_granular_gpt_oss_and_edge_shapes_match_t2_exact`, `t1_rel_sink_decode_head_grouped_high_occupancy_tails_match_t2_exact`. No new end-to-end tok/s is recorded in [PERFORMANCE_MATRIX.md](docs/PERFORMANCE_MATRIX.md).
- Fast-tier GGUF tiles dequantise through `T1DeqTile<F, BK>` in `gguf_deq_tile_t1.metal` (flat bank-conflict-free `STRIDE = BK + 8`). `<T1GgufQ6K, 64u>` covers the `BK = 64` callers (`t1_gguf_mm64`, `t1_gguf_mm16`, `t1_gguf_mm16_act`, `t1_gguf_mm16_sk`, `t1_moe_gguf_mm64`) and caches the 210-byte super-block across `(k0 & 127u) == 0u` and `64u` (`530 -> 210` bytes per super-block, no global loads on the second half, 0-ULP bit-identical `Bs`). `<T1GgufQ6K, 32u>` covers `BK = 32` `mm32` (`t1_gguf_mm32`, `t1_moe_gguf_mm32`) and does no global load when `(k0 & 127u)` is `64` or `96`. Every other format, including `Q8_0`, keeps the generic 16-element path. Q6_K decode (`gguf_q6k_t1.metal`) reads `packed_ushort4` through `as_type<uint2>` and pairs `(t = 0, t = 2)` before loading `ql1` for `(t = 1, t = 3)` with `-32.0f` still applied before each `dot`, and `t1_q6k_act` takes a uniform `row_stride_u` (`spillcheck` reports `kernelRegisterSpill = 0` for all `t1_gguf_q6k_*` pipelines). Tests in `tests/gguf_mapped/q6k_mapped.rs`: `q6k_t1_bk64_tiles_splitk_and_odd_boundaries_match_t2_and_are_deterministic`, `q6k_t1_moe_mm64_and_split_views_match_t2_and_are_deterministic`, `q6k_t1_decode_qmv_act_zero_weight_and_eof_bounds`.
- Q6_K weights are stored verbatim as the file's 210-byte blocks (105 LE `u16`s per 256-element super-block — `ql[128]`, `qh[64]`, `scales[16]`, `d` f16 — in a `Dtype::F16` raw bit-carrier, 6.5625 bpw) instead of a 212-byte repacked row; `GgufFormat::verbatim()` is now true for Q6_K and `GgufFormat::qs_dtype()` returns `Dtype::F16` for it. Mapped Q6_K tensors are used in place from the file via `FileImage::u16_view` (4-byte start alignment; `try_split_expert_rows` / odd-row views fall back to an owned `Prim::Copy` when `(offset * 2) % 4 != 0`), eliminating the Q6_K repack copy (Mistral Small 4 `down_exps` 31 GB; ~87% of owned expert bytes on Qwen4 UD-Q6_K_XL). T2 `RxQRead<RxGgufQ6K>` and T1 `T1QRead<T1GgufQ6K>` read 2-byte-aligned `packed_ushort2/4` (`PER = 4`); the T1 decode kernel (`gguf_q6k_t1.metal`) uses a quarter-per-lane, zero-shuffle `packed_ushort4` schedule. Every T2 hash in `tests/quant_layouts/quant_layout.rs` is bit-identical (0-ULP); mapped tests in `tests/gguf_mapped/q6k_mapped.rs`. Layout: [QUANT_LAYOUT.md](docs/QUANT_LAYOUT.md), [MAPPED_WEIGHTS.md](docs/MAPPED_WEIGHTS.md), [fp-contract/quant.md](docs/fp-contract/quant.md).
- Fast-tier dense `M in 2..=8` matmuls with K-contiguous weights run a new multi-row K-parallel GEMV (`dense_mv_t1.metal`: `t1_dense_mv_kc_m4_*` for `M in 2..=4`, `t1_dense_mv_kc_m8_*` for `M in 5..=8`; BN = 8 columns, 128 threads / 4 simdgroups, one weight `vec4` load reused across up to `MR` activation rows, `simd_sum` over lanes) before the GEMM paths, on f16 / bf16 / f32 operands (5 dtype tags) with 4-aligned strides/offsets and `K % 8 == 0`. Ultra-narrow `N` with `M >= 4`, `ceil(N / 8) * batch < 32` and `K >= 2048` still yields to split-K `t1_dense_mm16_sk` (`MV_MR_SPLITK_MAX_TGS`, `MV_MR_SPLITK_MIN_K`). Exact tier unchanged (`docs/FP_CONTRACT.md`); tests `t1_dense_mv_kc_mr_matches_t2_exact_and_is_deterministic`, `t1_dense_mv_kc_mr_dispatch_boundaries_locked`.
- MTP drafting schedules its draft step as one command buffer (`eval::eval_single_cb`, `submit_dispatches = BATCH_MAX_DISPATCHES`, so no mid-graph `SUBMIT_DISPATCHES` splits while the `BATCH_MAX_BYTES` / `BATCH_MAX_DISPATCHES` flush caps stay); all 6 `crate::eval` calls in `mtp::pick_draft_token_with_arrays` use it. Qwen4 `propose_draft_batch` collapses the per-row `row.try_argmax(-1)` into one multi-row `lg.try_argmax(-1)` + one bounds-checked readback (`read_batched_argmax`, `full_logit_rows` kept only for `DraftMaskPlan::Multiple` fallback), and greedy `DraftMaskPlan::Multiple` takes a GPU `try_argmax(-1)` fast-path that skips the CPU logit readback when `p_min <= 0` and the top-1 token is grammar-allowed. Bit-identical (`to_bits()` tests: `eval_single_cb_packs_over_64_dispatches_into_one_cb_bit_exact`, `eval_single_cb_keeps_byte_flush_cap`, `multi_row_argmax_single_cb_matches_per_row_bit_exact`, `pick_draft_token_multiple_fast_path_matches_masked_argmax_bit_exact`).
- `rustymetal generate --fuse-adapter DIR` loads a PEFT / Unsloth / rustymetal LoRA adapter and merges it into the dense float weights at load (`LoraAdapter::load_into` then `merge_attached(model, None)`): each weight keeps its dtype, `model.adapter` stays `None`, and quantised bases are refused fail-closed by the dense-float merge check. Refused beside `--adapter` or `--mtp K > 0`. Tests (`tests/lora_extra/fuse.rs`) pin bit-identical output versus `--adapter` / a merged checkpoint, an `f32` row gap `<= 1e-5`, the CLI refusals, and the quantised-base refusal.
- Qwen3 GGUF files with YaRN `rope.scaling` metadata load and run: `qwen3.rope.scaling.type = "yarn"` resolves to `Scaling::Yarn` (defaults beta 32/1, `truncate`, attention factor `yarn_mscale(factor, 1)`), so Ternary-Bonsai-1.7B (factor 4 from an 8192 context) loads instead of being refused like before. Qwen3 joins the existing YaRN allowlist (`llama`, `deepseek2`, `glm5next`, `gpt-oss`); combined `rope.scale_linear` / `rope_freqs.weight` still refuse, as do Qwen3Moe, Qwen2 and Qwen3.5. See [FP_CONTRACT_ROPE.md](docs/FP_CONTRACT_ROPE.md).
- Mapped GGUF and safetensors weights are page-aligned mmap windows (`HostMem::map_file_range`), each at most `min(maxBufferLength, 8 GiB)` and cut so a tensor that fits never straddles a window. Views use buffer-local offsets, so a tensor past the first 8 GiB of a file stays in place instead of being copied. The cap is 2·(2^32 − 1) bytes (was 2^32 − 1 words = 16 GiB): it is the largest page multiple that keeps a buffer-local element index in `u32` for 1-, 2- and 4-byte elements, so a BF16/F16 tensor past 8 GiB is now viewed in place rather than silently copied ([MAPPED_WEIGHTS.md](docs/MAPPED_WEIGHTS.md)).
- Qwen4 `per_layer_token_embd.weight` (the ~20 GiB `Q8_0` PLE table) is slice-read under `--no-mmap` and on hosts without a read-only map: only the table's own bytes are read into an owned buffer (`offset` 0), never the whole shard, with rows bit-identical to the mapped table (`crates/rustymetal/src/qwen4/ple.rs` tests). The table's byte range is validated against the file before anything is mapped or allocated (a range past EOF is `Error::Format`), `--prefetch` skips the tensor itself — `PleTable`'s `RAM >= 3x` warmup gate decides its residency — and advises only the shard's prefix and suffix around it. See [MAPPED_WEIGHTS.md](docs/MAPPED_WEIGHTS.md).
- Fast-tier gpt-oss MoE decode fuses `gate`/`up` expert biases + clamped `swiglu_oai` (`aux == 2`) and `down` expert bias (`aux == 1`) into `t1_moe_gguf_[bucket_]qmv[_act]` (Exact tier untouched); Inkling 2 decode (`t <= 4`) now routes onto split-K `t1_attn_rel_sink_decode` under `ExecMode::Fast`. The split-K rel-sink decode kernel (`rel_sink_attn_t1.metal`, `Tq <= 4`) is head-grouped and register-blocked: `G_BLK` query heads share a tile (`8` / `4` / `2` for `D = 64` / `128` / `256`) with two keys per lane in flight, and the split count follows the group count (`g_tiles = (H / Hkv).div_ceil(G_BLK)`, `splits = (vis / 64).clamp(1, 512.div_ceil(groups.max(1)).clamp(2, 64))`, dispatch `(splits, groups, 1)` then the reduce kernel). For `D = 64` each head's online-softmax scalars are kept in lane `g < G_BLK` and broadcast by `simd_shuffle`, so that head-grouped family is the high-occupancy path (short visible windows use the row-granular kernel in the Changed section above; 33 `t1_attn_rel_sink_decode*` names stay in the set, and the current `spillcheck` counts are 601 / 599). Tests: `t1_rel_sink_decode_head_groups_tails_and_tq_match_t2_exact`, `t1_rel_sink_decode_8k_context_odd_vis_and_determinism` (`tests/fast_t1_moe/rel_sink.rs`).
- A GGUF file with `prism.hadamard.*` metadata (PrismML's Hadamard-folded weights, whose matmul inputs are rotated) is refused
  at load with `Error::Unsupported`; it used to load as a different, broken model.
- Benchmark harness (`examples/bench_matrix.rs`, `scripts/bench_matrix.py`): `--kv-dtype auto` resolves after load to the
  model's activation dtype when that is `f16` / `bf16`, else `f16`, and the load `RESULT` line prints the resolved store
  as `kv_dtype=<name>` (`scripts/bench_matrix.py rx` now defaults to `auto`; a BF16-embedding GGUF refused a hardcoded `f16`
  store). The script records `kv_dtype_resolved` in the result JSON, keys `f16` and `auto` alike as `rx`, drops the
  hardcoded `--kv-dtype f16` from the `spec` serve command, and strips the `/usr/bin/time -l` footer before truncating a
  failed run's stderr (the truncation used to keep only the footer, hiding the child's error).

- `rustymetal::sha256` is a public module (`Sha256`, `sha256`, `sha256_hex`, `format_hex`, `STREAM_CHUNK_BYTES = 1 MiB`).

### Fixed

- Jinja floating-point modulo follows the divisor's sign, including for zero
  remainders. [Chat templates](docs/SERVE_REFERENCE.md#chat-template-limits)
- WSP portable export rejects factor values that overflow when rounded to BF16.
  [WSP export](docs/CLI_WSP.md#rustymetal-wsp-export)
- Dense DoRA merge rejects non-finite raw row norms before changing weights. AdamW commits
  moments and its step counter after all updates are built. LoRA checkpoint saves validate
  the optimizer and schedule before staging files, including that completed steps fit the schedule.
  [DoRA and AdamW contract](docs/FP_CONTRACT_DORA.md) · [LoRA checkpoints](docs/FP_CONTRACT_LORA_RESUME.md)
- GGUF streaming writes reject overflowing logical tensor shapes and stop after a tensor I/O
  error or a short chunked tensor. [GGUF writer](docs/QUANTIZE.md)
- HF tokenizer loading rejects missing IDs referenced by parsed post-processors. Serve auto-slot
  sizing and KV preflight avoid overflow in draft-depth and byte totals.
  [Tokenizer loading](docs/inference.md#tokenizer-loading-and-decoding) · [KV preflight](docs/fp-contract/kvcache.md#kv-memory-preflight)
- Qwen4 `generate --mtp` honors `--mtp-min-accept`, with rolling acceptance backoff
  and periodic one-token probes. [Generate MTP depth contract](docs/FP_CONTRACT_SAMPLING_EXT.md#5-mtp-depth-in-generate)
- HF-to-GGUF conversion refuses destinations that resolve to the shard index,
  `tokenizer.model`, or either chat-template sidecar. NemoChonk also guards its
  discovered shards. [Converter input protection](docs/QUANTIZE_SAFETENSORS.md#shared-converter-shard-selection-and-output)
- Cacheless Exact residual taps on Llama 4, gpt-oss, Muse-Glimmer, and Gemma 4
  use the delegate's Exact path even on a Fast model.
  [Steering contract](docs/FP_CONTRACT_STEER.md)

- PEFT LoRA, DoRA and IA³ loading rejects non-finite weights, including saved modules.
  Mixed-layout MoE IA³ also checks packed weights before per-expert weights replace them.
  GGUF LoRA loading rejects non-finite weights, negative or non-finite alpha, and nonzero
  alpha that produces a scale outside the positive normal F32 range.
  [Adapter loading contract](docs/fp-contract/lora.md)
- MoE SSD offload frees superseded prefill slots while preserving the replacement expert lookup. [Offload contract](docs/FP_CONTRACT_SSD_OFFLOAD.md#62-moeslotdirectory-determinism--two-phase-atomic-rollback)
- GGUF loading reports the one-based shard number without overflow when `split.no` is `usize::MAX` and `split.count` is absent. [Split GGUF loading](docs/MAPPED_WEIGHTS.md#opening-split-gguf)
- WSP Safetensors checkpoint export refuses sessions with host-only `PleTable` edits. Discovery preflight and runtime account for Phase 2 signed weights and the retained Pass 1 eigenvalues. [WSP contract](docs/FP_CONTRACT_WSP.md)

- MLA, Fast FlashDecoding, and KV rewind (`56fd8c11`). Exact CPU MLA reads the correct range for nonzero-offset views. Fast scalar split-K MLA propagates canonical NaNs. Fast FlashDecoding computes causal bounds in 64 bits, and its packed-Q8 API rejects non-floating queries and `offset + Tq` overflow. Turn rewind skips checkpoints longer than the prompt before hashing. [Attention contract](docs/fp-contract/attention.md) · [Flash and KV contract](docs/FP_CONTRACT_FLASH_KV.md) · [KV cache contract](docs/fp-contract/kvcache.md)
- In this release, Fast-tier Q8_0 GGUF prefill stopped using a `T1DeqTile<T1GgufQ8_0, …>` scale-cache specialization. Those specializations were removed from `gguf_deq_tile_t1.metal`; Q8_0 tiles took generic `T1DeqTile<F, BK>` (16 elements per thread, `t1_zero_half16` tail fill). `tests/fast_t1_gguf/mm_6kib.rs` (`t1_mm64_6kib_gguf_tails_nan_guards_and_determinism`) locks repeat `to_bits()` determinism and closeness to `try_gguf_matmul` for `K ∈ {32, 64, 96, 160, 192}`.
- `--low-mem` caps the idle Metal buffer pool (`alloc::set_max_cached_bytes(256 << 20)`) **before** the model is loaded in `generate` and `serve` (it ran after load, so the load could fill a larger pool); the PLE `PleTable` window barrier is carved out of the mapped Metal windows and its `PleSource::Owned` path clones an `Arc<Box<[u8]>>` instead of copying the table twice (`tests/alloc_counters/gemma4_zero_copy_memory.rs`, `filemap.rs`).
- Patched safetensors export guards (`save_patched_safetensors`, `lora-merge`, `wsp`): metadata symlink aliasing (base -> edit1 -> base) is refused, and a full non-mutating source/metadata/planned-patch preflight (including `meta_sources` aliasing `canon_out`, index/shard headers, tensor dtype and shape) now runs before `adapter.merge_into` even on an empty `out_dir`. `Whole` patches are emitted for Phi-3 fused `qkv_proj` / `gate_up_proj` and Mixtral / fused-v5 MoE layouts; `replay_edits_json` is pre-validated and snapshot/rollback-wrapped.
- Eval command buffers pin the active multi-window mapped weights read-only (`GpuBatch::pinned_mapped`, `OpenBatch::pin_readonly` via `ComputeEncoder::use_resource(buf, false)`, `GpuBatch::ensure_open` with the cold `open_batch` split out; `collect_pinned_mapped` deduplicates mapped windows by `Arc::as_ptr` and keeps `>= 2` windows within `75%` of `effective_wired_limit`, skipped under per-dispatch profiling or when fewer than 2 mapped `HostMem` windows are live process-wide). The collector scans ready nodes in order plus pending nodes' external inputs (`pos`-filtered), uses inline linear dedup up to 16 windows before a `HashSet<usize, PtrHash>`, early-exits when the running total exceeds the budget, and `effective_wired_limit` is cached once per process. Pinned windows no longer inflate `batch.bytes` / `batch.open_bytes`; 0-ULP `to_bits()` parity, budget/window-count gates, `Ready`-in-order and single-window fast-exit, and zero-leak teardown pinned by `eval/mapped_pin_tests.rs` and `tests/gguf_mapped/mapped_window_pin.rs`.
- Benchmark harness `--attn auto` (`examples/bench_matrix.rs`, `scripts/bench_matrix.py`): the example resolves `auto`
  after load to `flash` when `LlamaModel::low_mem_flash` holds (standard GQA, `head_dim <= 512`) and `exact`
  otherwise (Qwen4 QSA, Llama 4, Gemma 4, Inkling 2), prints the resolved implementation on the `RESULT kind=load`
  line as `attn=<exact|flash>`, and drops the `Gguf` handle right after `load_model_with`. The script's `rx` defaults
  `--attn` to `auto` and records `attn_resolved` in the result JSON; an explicit `--attn flash` on Qwen4 still fails
  closed with the QSA `Unsupported` error. Tests: `tests/cli_suite/bench_matrix_auto.rs` (`attn_auto_mapping`,
  `attn_auto_resolves_to_flash_on_standard_gqa`), `tests/models_misc/qwen4/split_gguf.rs`
  (`qwen4_skip_mtp_and_bench_matrix_attn_auto_is_exact`), `scripts/test_bench_matrix.py` (`AttnAuto`).
- Qwen4's `blk.<n>.nextn.*` MTP head now honours `GgufLoadOptions::skip_mtp` (the whole Qwen4 `mtp_layers` count is
  dropped, so `--mtp 0` / `--no-mtp` and `--draft-model` no longer map the head's weights or count them in
  `LlamaModel::weight_bytes`), matching the DeepSeek2 / GLM branches (`gguf/model.rs`).
- `filemap::plan_windows` drops spans whose page-aligned length exceeds the window cap: no window can hold them
  (`locate` returns `None` and the caller copies them), so they no longer allocate an unused Metal buffer. The cap
  stays `window_cap(max_buffer)`, so the rule is cap-generic and >cap single-tensor shards plan no window at all.
  Test: `filemap::tests::a_span_longer_than_the_cap_plans_no_window`.
- Fixed catastrophic cancellation on massive activations over zero weights in the T1 interleaved `Q4_K`, `Q5_K`, and `Q6_K` decode kernels (`gguf_q4k_t1.metal`, `gguf_q5k_t1.metal`, `gguf_q6k_t1.metal`), reducing max relative error from `1.6e-5..3.2e-5` to `~2.1e-8..2.6e-8` (T2 untouched).
- Fixed `fast_rel_sink.rs` decode vector-load alignment gate to check `EPT = D / 32` (`2/4/8`-element alignment for `D = 64/128/256`) and row-major `q`/`rt`, and dropped its unnecessary `simdgroup_f16_f32` gate on the `simd_sum`-only decode path.
- Single-model `serve` shutdown now fails the requests active on a slot with `503 server is shutting down` instead of dropping their reply channel and mapping to `500` (`scheduler channel closed unexpectedly`); it matches the router coordinator's shutdown path. Tests: `tests/serve/shutdown.rs` (`shutdown_answers_active_slot_with_503_never_500`, and the queued-jobs test now covers the active request).

## [0.4.0] - 2026-12-20

The first release since v0.3.1: new model families, vision input, tool-call parity with llama-server, quant
layouts and a benchmark matrix against llama.cpp.

### Added (models)

- Kimi-Linear (`kimi_linear`): MLA plus KDA linear-attention decoder with a sigmoid-gated MoE, the `kimi-k2`
  pre-tokenizer and the Kimi tool family; GGUF only. The chat template text is Moonshot's MIT-licensed one, kept with
  its notice in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
- NVIDIA Nemotron-H (`nemotron_h` / `nemotron_h_moe`: Nemotron-3 Nano 30B-A3B): Mamba2 scan kernel, hybrid
  Mamba2 / NoPE-attention / squared-ReLU MoE decoder, GGUF only ([contract](docs/FP_CONTRACT_NEMOTRON_H.md)).
- Nanbeige4.3-3B (`nanbeige`): a Llama decoder whose 22 blocks run twice with shared weights (44 KV slots, the
  final norm between loops), GGUF only ([contract](docs/FP_CONTRACT_NANBEIGE.md)). The SentencePiece tokenizer now
  honours `tokenizer.ggml.metaspace.prepend_scheme = first` (no dummy `▁` after a special token).
- MiniCPM5-15B-A2.5B (`minicpm5_moe`): gated-attention MoE decoder (sigmoid routing, shared expert, dense first block),
  the `minicpm5` pre-tokenizer and the `<function name=..><param name=..>` tool family ([contract](docs/FP_CONTRACT_MINICPM5.md)).

### Changed

- Decode and prefill speed (Fast tier, Exact unchanged): Qwen4 prefill about 1,440 to 1,500 tok/s (split-K narrow GEMMs,
  4-column GatedDeltaNet scan), Muse norm-pair and attention-gate fusions, Gemma 4 norm-pair fusion, GLM-4.7-Flash
  decode +15 to 29% from one-row dense matvec kernels. Measured against llama.cpp in
  [PERFORMANCE_MATRIX.md](docs/PERFORMANCE_MATRIX.md) and [QUANT_MATRIX.md](docs/QUANT_MATRIX.md); prefill is still 0.68 to 0.80 of llama.cpp.
- Mapped weights: Q4_K tensors stay zero-copy mapped from the GGUF file ([MAPPED_WEIGHTS.md](docs/MAPPED_WEIGHTS.md)).
- KV cache grows in 4096-row steps with a per-request reserve hint (`serve` bounds it by the context size), which
  removes the first-long-prompt growth stall.
- MLA decode attention (GLM-4.7-Flash, DeepSeek, Mistral Small 4) runs a `simdgroup_matrix` kernel in Fast mode
  (`tq == 1`, f16 latent, or bf16 on Apple9+, `dk` and `dv` multiples of 64): GLM-4.7-Flash about 52 -> 56 tok/s at 8k and 27 -> 36 at 32k
  of context (from 4096 visible keys; shorter contexts keep the scalar kernel). Its bits differ from the previous Fast kernel; Exact is unchanged. `RUSTYMETAL_MLA_SCALAR=1` restores the old kernel.
- A reasoning thought (`<think>` / `[THINK]`) no longer ends with the whitespace before its close tag or the
  call that ended it, and an answer that begins with a Qwen-XML tool call has no blank `content`.

### Breaking changes

- Rust API: `hf_to_gguf::ConvertOptions` gained the field `on_tensor: Option<TensorHook>`. Code that builds the
  struct literally must add `on_tensor: None` (or use `ConvertOptions::new`).
- `rustymetal quantize` now writes the output beside its destination and renames it into place; it refuses a
  directory, an input file, a missing directory or an unwritable target before reading any model. A run that
  used to overwrite a file in place now fails fast.
- Flag combinations that were silently ignored are now refused (`generate`, `serve`; router modes refuse
  single-model flags). Scripts that passed ineffective flags see an error instead of a quiet no-op.
- `serve` refuses `--lora` where it is not applied, and
  trainers refuse architectures that have no adapters at construction rather than later.
- Quantised output is re-pinned to the 1.2.0 reference (GGUF encoders compute in plain IEEE `f32`; 4-dim tensor
  infos are written like the reference): files re-quantised with 0.4.0 can differ byte for byte from ones written by 0.3.1.
- No CLI flag was removed or renamed since v0.3.1 (checked by diffing every subcommand's `--help`); the C ABI
  header only gained symbols (sampler chain, LoRA adapters, `ExecMode`).

### Added

- **Vision input (`--mmproj`)** for Qwen4, Gemma 4, Mistral Small 4 (`pixtral`) and Muse Glimmer 1.5, in `serve`
  (OpenAI `image_url`, Anthropic `image`, Ollama `images`, Responses `input_image`; up to 16 images, 256 MiB media
  budget, never persisted) and `generate --image`; per-model `mmproj` in the router (`-m ALIAS=PATH,mmproj=PATH`
  or the `mmproj` key of `--models-config`); `--image-min-tokens` / `--image-max-tokens`. Zero-crate JPEG
  (baseline + progressive), PNG, GIF, BMP and WebP (lossy + lossless) decoders ([VISION.md](docs/VISION.md)).
- **Models:** Mistral Small 4 119B-A6B (`mistral4`, with HF to GGUF conversion), Muse Glimmer 1.5 (1M context,
  `reasoning_effort` levels), gpt-oss (`gpt-oss` GGUF, MXFP4, Harmony template; 20B and 120B files checked against llama.cpp, [EVAL.md](docs/EVAL.md)), Llama 3.1
  `rope_freqs` GGUFs, Mistral / Mixtral / Phi-3 sliding windows, GLM-5 Next and Mistral 3 (YaRN + Tekken), the
  encoder family (RoBERTa, ModernBERT, Jina v2, NeoBERT, EuroBERT, EmbeddingGemma, T5; `rustymetal embed`,
  `/v1/embeddings`), MTP drafting for DeepSeek2 / GLM / GLM-5.
- **Tool calling parity with llama-server:** Gemma 4, DeepSeek, GLM, Mistral (Nemo / v0.3 lists with call ids,
  Ministral 3 / Devstral / Small 3.2 / 4), Muse Glimmer ATEM and Inkling 2 formats, `parallel_tool_calls`,
  `tool_choice` `auto` armed on the same triggers as llama-server (token-checked), `[THINK]` reasoning channel,
  llama-server-compatible `finish_reason` and usage chunk ([SERVE_TOOLS_PARITY.md](docs/SERVE_TOOLS_PARITY.md)).
- **Serving:** multi-model router (`-m ALIAS=PATH`, `--models-config`, `--memory-budget`, lifecycle, weighted
  scheduling, telemetry; [SERVE_ROUTER.md](docs/SERVE_ROUTER.md)); OpenAI Responses API; logprobs, `logit_bias`,
  `/tokenize`, `/detokenize`, `/apply-template`, `--metrics`; draft-model and batched n-gram speculative decoding;
  slot save / restore, `--cache-disk`, `--context-shift`; runtime multi-adapter LoRA (`--lora`, `--lora-scaled`,
  `/lora-adapters`) and control vectors; `--slots auto`, `--profile`, `--coop-prefill-chunk`, continuous piggyback
  prefill + decode; the router reports ready only after its preloaded models attach.
- **Quantisation:** streaming HF safetensors to GGUF to quantised output in one pass (no intermediate file),
  `q4_1`, `q4_k_s`, `q3_k_l`, `mxfp4_moe`, `--tensor-type[-file]`, `--leave-output-tensor`, `--output-tensor-type`,
  `--token-embedding-type`; loading `MXFP4`, `IQ1_S`, `IQ1_M`, `TQ1_0`, `TQ2_0`; Gemma 4 `imatrix`.
- **Steering and abliteration:** the `rustymetal abliterate` subcommand (probe, steer, lora, excise, verify; five
  direction estimators, MoE expert-granular surgery, KL-constrained auto-select) and steering on gpt-oss and
  DeepSeek2 ([CLI_STEER.md](docs/CLI_STEER.md)).
- **LoRA:** GGUF LoRA adapters name their modules in `target_modules`, shared-expert tensors load from GGUF
  adapters, mixed ranks survive `save_peft`; native batched decode with an active adapter.
- **C ABI / Python:** sampled generation, LoRA adapters and `ExecMode` in `librustymetal_capi` and the `ctypes`
  package; stale-KV and poisoned-model recovery checks.
- **Speed (Fast tier):** split-K and vectorised T1 kernels for GGUF / MoE GEMM, flash attention up to head dim 512,
  T1 split-K decode attention at any key count, batched MTP and GatedDeltaNet rollback, 2.8x faster load of a 109B
  model (inline repack on a parallel pool), non-absorbed MLA prefill.
- **Q4_K, Q5_K and Q6_K interleaved row layout** (in memory only, GGUF files unchanged): one array per row and new
  decode matvec kernels; Muse Glimmer 1.5 decode at 64 tokens of context 26.4 to 28.6 tok/s from Q4_K alone; the decode
  matvec reads 47 to 75% more bytes per second for Q5_K and 12 to 32% for Q6_K ([QUANT_LAYOUT.md](docs/QUANT_LAYOUT.md)).
- **Q4_0 pair-interleaved row layout** (in memory only): 9 words per two 32-element blocks, no extra bytes, and new
  decode matvec kernels (+13 to +27% GB/s on the Muse 1.5 shapes, [QUANT_LAYOUT.md](docs/QUANT_LAYOUT.md)); **gpt-oss
  decode attention** runs a split-K Fast kernel instead of the three-stage exact one (8k-context decode 63 to 100 tok/s on the 20B).
- **Tooling:** `make lint` prunes the macOS GPU shader archive cache (`RUSTYMETAL_GPU_CACHE_*`, [developing.md](docs/developing.md)).

### Changed

- rustymetal tracks the latest stable Rust (tested on 1.100.1; run `rustup update` first). The manifest keeps a feature-driven floor,
  `rust-version = "1.88"` (let-chains; the workspace builds, tests and examples included, on 1.88.0), inherited by every crate. Three atomic `try_update` calls became one
  compare-exchange helper, so the code does not depend on Rust 1.95; new Clippy range-loop lints from 1.100 were fixed
  The workspace `homepage` is `https://rustymetal.org` (`Cargo.toml` `[workspace.package]`).
- The GitHub Actions workflow was removed (it kept failing; hosted macOS runners have no Metal access); `make check` is the gate.
- `--low-mem` also picks flash attention up to head dim 512.
- Memory accounting separates mapped weight files from owned buffers (`alloc::owned_bytes`, `mapped_bytes`);
  quantised tensors release their file pages after the repack.
- The C ABI `rx_version` reports the crate version; `GET /api/version` keeps its fixed Ollama-compatible `version` and
  gains `rustymetal_version` with the crate version.
- Docs reconciled with the code: the serve reference moved to SERVE_REFERENCE.md, the quantize reference to
  CLI_QUANTIZE.md, the AMD 8-K comparison to EVAL.md and the serving benchmarks to SERVE_TUNING.md.

### Fixed

- Quantize partial-file handling (unique partial per run, no locks, Ctrl-C cleanup, inode checks before rename).
- Many `serve` issues found in review: draft-model failures cost a step instead of the request, router
  scheduling and lifecycle (13 findings), a dormant lazy grammar no longer changes the decode path, Anthropic
  non-streaming `stop_reason`, Qwen XML parallel calls, context shift on every endpoint.
- GGUF: real tensor dims kept (padding stripped only in 4-dim 1.2.0 files), Qwen ignores `attention.sliding_window`,
  `HostMem::zeroed` page alignment, MLA `weight_bytes` count.
- Grammar masks no longer fail on run-chain look-ahead errors; top-k sampling no longer sorts the vocabulary.
- Mistral Small 4: MoE down projection on the f32 schedule, Llama-4 query temperature, YaRN log multiplier.
- WebP: group-count DoS, shared header check, lenient RIFF size.

### Known issues

- `encoder_server_bounds_connections` is timing-sensitive under heavy machine load; rerun once if it alone fails.
- `moe_expert_lora_training_dropout_peft_and_gguf_bit_exact` failed once (GPU != CPU) under heavy load and passed
  on rerun; under investigation.
- Speed: decode still trails llama.cpp on Q4_K models; numbers and the remaining gap are in
  [PERFORMANCE.md](docs/PERFORMANCE.md).
- Mistral Small 4 (72.6 GB Q4_K_M) loads and passes its checks, but only 25.7 GB of it stays mapped (16 GiB per view),
  so a clean decode benchmark on a 96 GB machine is not recorded.
- The Nemotron template is a clean-room synthetic one
  (NVIDIA's license is not permissive), so its real-template check is not part of this release.
- Not on this release: video or audio input, animated WebP, `NVFP4`, `Q1_0`/`Q2_0`, EAGLE / DFlash drafters, MoE expert
  streaming from disk, paged KV in `serve` ([ROADMAP.md](docs/ROADMAP.md)).

### Verification

Real-model checks recorded in the repository (M3 Ultra, macOS 27): Muse Glimmer 1.5 against llama.cpp on the same
GGUF, 3,060 scored tokens: PPL 6.1883 vs 6.1885, mean KLD 1e-6, top-1 equal on 100 % of positions, chat template
byte-equal to jinja2 ([FP_CONTRACT_MUSE_GLIMMER.md](docs/FP_CONTRACT_MUSE_GLIMMER.md)). Vision: first-token KL
against the reference 0.0000 to 0.0002 on Gemma 4 26B and 0.017 on Qwen4-35B for a photo, projector row parity per
image in [VISION.md](docs/VISION.md). Mistral Small 4: embedded chat template pinned to jinja2 goldens, `pixtral`
tower checked against transformers on a random tower, tokenizer checked on the real vocabulary. Smoke run for this
release on Qwen3-8B Q4_K_M and Qwen3.5-0.8B: `generate`, `serve` (chat, streaming, tools, embeddings, OpenAI Python
client), `imatrix`, `quantize`, `lora-train` and `generate --adapter` all pass from a fresh clone. `make check`
passed three times in a row. Platform: tested on macOS 27 / M3 Ultra only (macOS 15+ expected, Metal Shading Language 3.2 required); `make check` also passes on Rust 1.100.1; the workspace builds with 1.88.0 and 1.99.1.

[0.4.0]: https://github.com/kylebamboo/rustymetal/compare/v0.3.1...v0.4.0
