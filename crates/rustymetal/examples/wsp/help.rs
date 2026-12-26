//! Help text for `rustymetal wsp` subcommands.

pub const HELP: &str = "\
usage:
  rustymetal wsp auto-deloop --model <dir|file.gguf> --prompts <file> --budget <10|25|50> [options]
  rustymetal wsp edit --model <dir|file.gguf> (--contrastive-spans <jsonl> | --kv-axioms <jsonl> --load-cov <cov>) [options]
  rustymetal wsp build-cov --model <dir|file.gguf> --corpus <txt> --save-cov <path.cov> [--target dense|moe|auto] [--layers <spec>] [--layer-chunk <n>] [--ctx 512] [--max-tokens <n>] [--cpu]
  rustymetal wsp unlearn --model <dir|.gguf> --forget-spans <jsonl> --retain-spans <jsonl> --load-cov <path.cov> (--cov-corpus-sha256 <64-hex> | --retain-corpus <txt> [--cov-ctx 512] [--cov-max-tokens <n>]) [--session-state <p>] [--span-only] [--layer-range <a..b>] [--top-experts <n>] [--audit-layers [<spec>]] [--ple-damp <f>] [--targets routed-experts|moe|dense|auto] [--out <dir>] [--cpu]
  rustymetal wsp probe-depth --model <dir|.gguf> --spans <jsonl> [--layers <spec>] [--wsp-patch <p>] [--allow-routed-experts] [--igd-warn 0.5] [--out <p>] [--cpu]
  rustymetal wsp implant --model <dir|.gguf> --axioms <jsonl> --load-cov <path.cov> [--session-state <p>] [--targets routed-experts|moe|dense|auto] [--max-nll-drift <f>] [--out <dir>] [--cpu]
  rustymetal wsp tune-loop --model <dir> --x0 <x0> --edits <edit> --out <out_dir> [options]
  rustymetal wsp discover --model <dir> --harmful <h.jsonl> --benign <b.jsonl> --rank <4> --out <edit> [--max-rank 16] [--batch-size 64] [--seq-len 128] [--moe-chunk-tokens 8192] [--cpu] [--skip-preflight] [--trace-peak-mem]
  rustymetal wsp cache-prelude --model <dir> --prompts <cal.jsonl> --out <x0> [--slot 26] [--batch-size 64] [--seq-len 128] [--cpu] [--skip-preflight] [--trace-peak-mem]
  rustymetal wsp apply-edits --model <src-dir|file.gguf> --edits <edits.json|session_state.json|edit.safetensors> --out <dir|file.gguf> [options]
  rustymetal wsp export --edits <edits.json|session_state.json|edit.safetensors> --model <src-dir|file.gguf> --format <peft|gguf-lora|edit-safetensors> --out <dir|file> [options]
  rustymetal wsp verify-quant (--base-bf16 <dir> | --base-float-gguf <file.gguf>) (--edited-bf16 <dir> | --edited-float-gguf <file.gguf>) --edits <edits.json> --base-gguf <file> --edited-gguf <file> [--imatrix <path>] [--min-act-snr-db 18.0]

auto-deloop options:
  --model <dir|file.gguf>  Float safetensors directory or mixed-float .gguf file (required)
  --prompts <file>         One prompt per non-empty line (required; empty refused)
  --budget <10|25|50>      Hard forward-pass budget: 10, 25, or 50 (required)
  --top-cols <n>           Top columns per layer/target to edit (default: 24 on Inkling 2 --target attention, 64 otherwise; >= 1)
  --max-kl <f>             Max T0 KL divergence KL(base || edited) (default: 0.08, finite >= 0; note: 3-5+ chained edits on looped Inkling 2 o_proj should use --max-kl <= 0.012)
  --edit-kind <k>          Edit operation: project | scale (default: project)
  --target <t>             Target family: dense | attention | moe | auto (default: auto)
  --layer-chunk <n>        Layers tapped per probe pass (default: 2, 1..=num_layers)
  --corpus <file>          Optional text corpus for T0 PPL guard (<= 1% rel change)
  --max-new-tokens <n>     Max greedy rollout tokens per prompt (default: 128)
  --seed <u64>             Deterministic seed recorded in edits.json (default: 0)
  --out <dir>              Output directory for edits.json (default: .)
  --save-checkpoint <dir>  Export patched safetensors checkpoint directory
  --save-gguf <file>       Export APFS CoW float-patched .gguf on accept (mutually exclusive with --save-checkpoint/--copy-shards)
  --copy-shards            Copy untouched shards instead of symlinking them
  --low-mem                Cap Metal buffer pool at 256 MiB
  --cpu                    Run on CPU reference stream instead of Metal GPU

edit options:
  --model <dir|file.gguf>           Float safetensors directory or mixed-float .gguf file (required)
  --contrastive-spans <jsonl>       Token-ID contrastive spans JSONL (mutually exclusive with --contrastive-pairs/--kv-axioms)
  --contrastive-pairs <jsonl>       Plain-text contrastive pairs JSONL (mutually exclusive with --contrastive-spans/--kv-axioms)
  --kv-axioms <jsonl>               Regime-2 associative KV axioms JSONL (requires --load-cov)
  --load-cov <path.cov>             RMXWCOV v1 covariance cache for AlphaEdit null-space projection
  --null-lambda <f>                 Null-space weight lambda_null >= 0 (default: 1.0)
  --ridge-lambda <f>                Absolute ridge lambda2 > 0 (default: 1e-2)
  --prev-lambda <f>                 Prior-round K1 folding weight lambda_prev >= 0 (default: 1.0)
  --dense-nullspace                 Opt-in full-width cols:None AddLowRank (default: column-sparse C)
  --protect-spans <jsonl>           Optional token-ID spans JSONL to seed protected FFN direction
  --no-default-protect-spans        Disable bundled benign default --protect-spans anchors for --contrastive-pairs
  --layer <n>                       Optional physical target layer (default: auto-selected)
  --allow-looped-layer              Allow targeting a recurrent layer and warn about amplification
  --min-domain-consistency <f>      Min fraction of 5 canonical buckets voting positive in [0.0, 1.0] (default: 0.80 when domain_bucket set)
  --budget <10..=2000>              Hard forward-pass budget in 10..=2000 (default: 25)
  --strict-budget                   Require enough forward passes to cover all edit and protect records
  --top-cols <n>                    Top columns per layer/target to edit (default: 24 on Inkling 2 --target attention, 64 otherwise; >= 1)
  --max-kl <f>                      Max T0 KL divergence KL(base || edited) (default: 0.08, finite >= 0; note: 3-5+ chained edits on looped Inkling 2 o_proj should use --max-kl <= 0.012)
  --max-cum-kl <f>                  Max cumulative T0 KL divergence KL(W0 || edited) vs stock W0 (default: 0.06 when --max-kl <= 0.06, else --max-kl; finite >= 0)
  --edit-kind <k>                   Edit operation: project | scale (default: project)
  --target <t>                      Target family: dense | attention | moe | auto (default: auto)
  --layer-chunk <n>                 Layers tapped per probe pass (default: 2, 1..=num_layers)
  --corpus <file>                   Optional text corpus for T0 PPL guard (<= 1% rel change)
  --seed <u64>                      Deterministic seed recorded in edits.json (default: 0)
  --out <dir>                       Output directory for edits.json (default: .)
  --save-checkpoint <dir>           Export patched safetensors checkpoint directory
  --session-state <file>            Resume/persist session.json v1 atomically on accept (mutually exclusive with --wsp-patch)
  --wsp-patch <file>                Apply edits.json v2/v3 or session.json v1 to safetensors or dense Qwen4 GGUF (mutually exclusive with --session-state)
  --ple PATH, --offload auto|engram|none
                                    GGUF PLE override and streaming mode, with either space or equals syntax
                                    Available for auto-deloop, edit, build-cov, unlearn, probe-depth, implant, apply-edits
                                    PLE over 8 GiB requires streaming. --cpu conflicts with --offload engram
  --targets routed-experts          Permit only routed expert down-projection edits
  --allow-routed-experts            Opt in to routed MoE expert targets (MoeDown/Gemma4MoeDown) when replaying --wsp-patch/--session-state or editing
  --save-gguf <file>                Export APFS CoW float-patched .gguf on accept (mutually exclusive with --save-checkpoint/--copy-shards)
  --copy-shards                     Copy untouched shards instead of symlinking them
  --low-mem                         Cap Metal buffer pool at 256 MiB
  --cpu                             Run on CPU reference stream instead of Metal GPU

apply-edits options:
  --model <src-dir|file.gguf>  Source safetensors checkpoint directory or .gguf file (required)
  --edits <path>               edits.json v2/v3, session_state.json v1, or edit.safetensors (required)
  --out <dir|file.gguf>        Output patched safetensors directory or CoW .gguf file (required)
  --scale <f>                  Default / prelude gain multiplier for edit.safetensors (default: 1.0)
  --loop-scale <f>             Looped-core region gain multiplier (default: --scale)
  --coda-scale <f>             Post-loop coda region gain multiplier (default: --scale)
  --mtp-scale <f>              MTP block gain multiplier (default: --scale)
  --loop-layers <START..END>   Explicit looped layer range (auto-detected from config.json if omitted)
  --feedback-rounds <1..=16>   MXFP8/FP8 frozen-scale feedback rounds (default: 4)
  --max-scale-bump <u8>        Max UE8M0 +1 scale bumps per block (default: 1)
  --no-mtp                     Skip MTP layers (>= num_hidden_layers)
  --copy-shards                Copy untouched shards instead of symlinking/CoW-cloning them
  --dirty-shards-only          Write only modified shards + patch_manifest.json overlay (HF dir only)
  --allow-routed-experts       Opt in to routed MoE expert targets (MoeDown/Gemma4MoeDown)
  --low-mem                    Cap Metal buffer pool at 256 MiB and flush before streaming export
  --cpu                        Run on CPU reference stream instead of Metal GPU

export options (header-only, zero GPU):
  --edits <path>               edits.json v2/v3, session_state.json v1, or edit.safetensors (required)
  --model <src-dir|file.gguf>  Base safetensors directory or .gguf file for headers/shapes (required)
  --format <fmt>               Output format: peft | gguf-lora | edit-safetensors (required)
  --out <dir|file>             Output directory (peft) or file (gguf-lora / edit-safetensors) (required)
  --dtype <f32|bf16>           Export tensor dtype (default: f32)
  --scale / --loop-scale / --coda-scale / --mtp-scale / --loop-layers  Region scaling
  --include-mtp                Include MTP layers (>= num_hidden_layers) in exported adapter

verify-quant options:
  --base-bf16 <dir>               Base BF16/F16/F32 safetensors checkpoint directory (mutually exclusive with --base-float-gguf)
  --base-float-gguf <file.gguf>   Base float (F32/F16/BF16) reference .gguf file
  --edited-bf16 <dir>             Edited BF16/F16/F32 safetensors checkpoint directory (mutually exclusive with --edited-float-gguf)
  --edited-float-gguf <file.gguf> Edited float (F32/F16/BF16) reference .gguf file
  --edits <edits.json>            Session edits.json report with targets + col_indices (required)
  --base-gguf <file>              Base quantised .gguf file (required)
  --edited-gguf <file>            Edited quantised .gguf file (required)
  --imatrix <path>                Optional GGUF or legacy .dat importance matrix for T0 f64 act_edit_snr_db
  --min-act-snr-db <f>            Min pooled activation-weighted Edit-Delta SNR in dB (default: 18.0; requires --imatrix)

general options:
  -h, --help                      Print this help and exit (or `rustymetal wsp <subcommand> --help`)";
