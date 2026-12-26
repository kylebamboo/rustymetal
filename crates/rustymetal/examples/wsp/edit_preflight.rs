//! Argument parsing and CPU-side preflight for `wsp edit`.

use super::{EditKind, HELP, TargetKind, die_usage, next_val};
use rustymetal::wsp::miner::{ContrastiveTextPair, LabeledContrastiveSpan};
use rustymetal::wsp::{KvAxiomRecord, NullSpaceHyperparams};
use rustymetal::nn::LoopedSpan;
use rustymetal::{Device, Error, Result};
use std::path::PathBuf;

pub struct EditArgs {
    pub model: PathBuf,
    pub contrastive_spans: Option<PathBuf>,
    pub contrastive_pairs: Option<PathBuf>,
    pub contrastive_text_pairs: Vec<ContrastiveTextPair>,
    pub contrastive_records: Vec<LabeledContrastiveSpan>,
    pub kv_axioms: Option<PathBuf>,
    pub kv_axiom_records: Vec<KvAxiomRecord>,
    pub load_cov: Option<PathBuf>,
    pub nullspace_hp: NullSpaceHyperparams,
    pub dense_nullspace: bool,
    pub protect_spans: Option<PathBuf>,
    pub no_default_protect_spans: bool,
    pub protect_records: Option<Vec<LabeledContrastiveSpan>>,
    pub layer: Option<usize>,
    pub has_domain_buckets: bool,
    pub min_domain_consistency: Option<f64>,
    pub budget: usize,
    pub allow_looped_layer: bool,
    pub strict_budget: bool,
    pub top_cols: Option<usize>,
    pub max_kl: f64,
    pub max_cum_kl: f64,
    pub edit_kind: EditKind,
    pub target: TargetKind,
    pub layer_chunk: usize,
    pub corpus: Option<PathBuf>,
    pub seed: u64,
    pub out_dir: PathBuf,
    pub save_checkpoint: Option<PathBuf>,
    pub session_state: Option<PathBuf>,
    pub wsp_patch: Option<PathBuf>,
    pub allow_routed_experts: bool,
    pub routed_experts_only: bool,
    pub save_gguf: Option<PathBuf>,
    pub copy_shards: bool,
    pub low_mem: bool,
    pub device: Device,
}

pub(super) fn parse_edit_args(args: &[String]) -> EditArgs {
    let mut model = None;
    let mut parsed = EditArgs::default();
    let (mut seen_target, mut max_cum_kl) = (false, None);
    let mut it = args.iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                println!("{HELP}");
                std::process::exit(0);
            }
            "--model" => model = Some(PathBuf::from(next_val(&mut it, "--model"))),
            "--contrastive-spans" => {
                parsed.contrastive_spans = Some(PathBuf::from(next_val(&mut it, "--contrastive-spans")));
            }
            "--contrastive-pairs" => {
                parsed.contrastive_pairs = Some(PathBuf::from(next_val(&mut it, "--contrastive-pairs")));
            }
            "--kv-axioms" => {
                parsed.kv_axioms = Some(PathBuf::from(next_val(&mut it, "--kv-axioms")));
            }
            "--load-cov" => {
                parsed.load_cov = Some(PathBuf::from(next_val(&mut it, "--load-cov")));
            }
            "--null-lambda" => {
                parsed.nullspace_hp.lambda_null = next_val(&mut it, "--null-lambda").parse().unwrap_or(f64::NAN);
            }
            "--ridge-lambda" => {
                parsed.nullspace_hp.lambda2 = next_val(&mut it, "--ridge-lambda").parse().unwrap_or(f64::NAN);
            }
            "--prev-lambda" => {
                parsed.nullspace_hp.lambda_prev = next_val(&mut it, "--prev-lambda").parse().unwrap_or(f64::NAN);
            }
            "--dense-nullspace" => parsed.dense_nullspace = true,
            "--protect-spans" => {
                parsed.protect_spans = Some(PathBuf::from(next_val(&mut it, "--protect-spans")));
            }
            "--no-default-protect-spans" => parsed.no_default_protect_spans = true,
            "--layer" => {
                let raw = next_val(&mut it, "--layer");
                let l: usize = raw.parse().unwrap_or_else(|_| {
                    die_usage(&format!("--layer must be a non-negative integer, got {raw:?}"))
                });
                parsed.layer = Some(l);
            }
            "--min-domain-consistency" => {
                let raw = next_val(&mut it, "--min-domain-consistency");
                let f: f64 = raw.parse().unwrap_or_else(|_| {
                    die_usage(&format!(
                        "--min-domain-consistency must be finite in [0.0, 1.0], got {raw:?}"
                    ))
                });
                if !f.is_finite() || !(0.0..=1.0).contains(&f) {
                    die_usage(&format!(
                        "--min-domain-consistency must be finite in [0.0, 1.0], got {raw:?}"
                    ));
                }
                parsed.min_domain_consistency = Some(f);
            }
            "--allow-looped-layer" => parsed.allow_looped_layer = true,
            "--strict-budget" => parsed.strict_budget = true,
            "--budget" => {
                let raw = next_val(&mut it, "--budget");
                let b: usize = raw.parse().unwrap_or_else(|_| {
                    die_usage(&format!("--budget must be in 10..=2000, got {raw:?}"))
                });
                if !(10..=2000).contains(&b) {
                    die_usage(&format!("--budget must be in 10..=2000, got {raw:?}"));
                }
                parsed.budget = b;
            }
            "--top-cols" => {
                let raw = next_val(&mut it, "--top-cols");
                let n: usize = raw.parse().unwrap_or_else(|_| {
                    die_usage(&format!("--top-cols must be >= 1, got {raw:?}"))
                });
                if n == 0 {
                    die_usage("--top-cols must be >= 1, got 0");
                }
                parsed.top_cols = Some(n);
            }
            "--cpu" => parsed.device = Device::Cpu,
            other => super::parse_edit_guard_or_output(other, &mut it, &mut parsed, &mut seen_target, &mut max_cum_kl),
        }
    }

    parsed.model = model.unwrap_or_else(|| die_usage("edit requires --model and --contrastive-spans"));
    super::finish_edit_args(parsed, max_cum_kl)
}

pub(super) fn check_looped_layer_preflight(
    spans: &[LoopedSpan],
    target_layer: usize,
    n_layers: usize,
    allow_looped_layer: bool,
) -> Result<Option<String>> {
    let Some(span) = spans.iter().find(|s| s.num_passes > 1 && (s.start..s.end_excl).contains(&target_layer)) else {
        return Ok(None);
    };
    let (region, hint) = if span.start == 0 && span.end_excl == n_layers {
        (format!("{}x-looped stack", span.num_passes), "pass".into())
    } else {
        let core = format!("{}x-looped core L{}..L{}", span.num_passes, span.start, span.end_excl - 1);
        let hint = if span.end_excl < n_layers {
            format!("target unlooped coda L{}..L{} or pass", span.end_excl, n_layers - 1)
        } else {
            "pass".into()
        };
        (core, hint)
    };
    if !allow_looped_layer {
        return Err(Error::InvalidArgument(format!(
            "refusing --layer {target_layer} inside {region}; {hint} --allow-looped-layer"
        )));
    }
    Ok(Some(format!(
        "warning: wsp edit: --layer {target_layer} is inside {region}; recurrent amplification may occur"
    )))
}

#[derive(Debug, PartialEq, Eq)]
pub(super) struct ProbeCoverage {
    pub(super) protect: usize,
    pub(super) edit: usize,
    pub(super) total: usize,
    pub(super) min_required: usize,
}

pub(super) fn contrastive_coverage(
    budget: usize,
    overhead: usize,
    protect_costs: &[usize],
    edit_costs: &[usize],
) -> ProbeCoverage {
    let min_required = overhead + protect_costs.iter().chain(edit_costs).sum::<usize>();
    let mut remaining = budget.saturating_sub(overhead);
    // Protect directions are seeded first. Keep room for the primary edit pair.
    let mut protect_budget = remaining.saturating_sub(edit_costs.first().copied().unwrap_or(0));
    let protect = affordable_prefix(protect_costs, &mut protect_budget);
    remaining -= protect_costs[..protect].iter().sum::<usize>();
    ProbeCoverage {
        protect,
        edit: affordable_prefix(edit_costs, &mut remaining),
        total: protect_costs.len() + edit_costs.len(),
        min_required,
    }
}

fn affordable_prefix(costs: &[usize], remaining: &mut usize) -> usize {
    costs.iter().take_while(|&&cost| {
        if cost > *remaining {
            return false;
        }
        *remaining -= cost;
        true
    }).count()
}

pub(super) fn check_probe_budget(
    budget: usize, coverage: &ProbeCoverage, strict: bool, warn: impl FnOnce(&str),
) -> Result<()> {
    if budget >= coverage.min_required {
        return Ok(());
    }
    let (kept, total, min_required) = (coverage.protect + coverage.edit, coverage.total, coverage.min_required);
    let message = format!(
        "wsp edit: --budget {budget} covers {kept}/{total} pairs (needs --budget >= {min_required} for full coverage)"
    );
    warn(&format!("warning: {message}"));
    if strict {
        return Err(Error::InvalidArgument(message));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inkling_loop_core_requires_opt_in_at_both_boundaries() -> Result<()> {
        let spans = [LoopedSpan { start: 6, end_excl: 18, num_passes: 3 }];
        for layer in [6, 17] {
            assert!(matches!(
                check_looped_layer_preflight(&spans, layer, 24, false),
                Err(Error::InvalidArgument(message)) if message == format!(
                    "refusing --layer {layer} inside 3x-looped core L6..L17; target unlooped coda L18..L23 or pass --allow-looped-layer"
                )
            ));
            assert_eq!(
                check_looped_layer_preflight(&spans, layer, 24, true)?,
                Some(format!("warning: wsp edit: --layer {layer} is inside 3x-looped core L6..L17; recurrent amplification may occur"))
            );
        }
        for layer in [5, 18, 23] {
            for allow in [false, true] {
                assert_eq!(check_looped_layer_preflight(&spans, layer, 24, allow)?, None);
            }
        }
        Ok(())
    }

    #[test]
    fn inkling_loop_without_coda_gives_override_hint() -> Result<()> {
        let mut span = LoopedSpan { start: 6, end_excl: 18, num_passes: 3 };
        assert!(matches!(check_looped_layer_preflight(&[span], 17, 18, false),
            Err(Error::InvalidArgument(msg)) if msg == "refusing --layer 17 inside 3x-looped core L6..L17; pass --allow-looped-layer"));
        span.num_passes = 1;
        assert_eq!(check_looped_layer_preflight(&[span], 17, 18, false)?, None);
        Ok(())
    }

    #[test]
    fn nanbeige_and_glm54_loop_spans_require_opt_in() -> Result<()> {
        let nb = [LoopedSpan { start: 0, end_excl: 24, num_passes: 2 }];
        assert!(matches!(check_looped_layer_preflight(&nb, 0, 24, false),
            Err(Error::InvalidArgument(msg)) if msg == "refusing --layer 0 inside 2x-looped stack; pass --allow-looped-layer"));
        assert_eq!(check_looped_layer_preflight(&nb, 0, 24, true)?,
            Some("warning: wsp edit: --layer 0 is inside 2x-looped stack; recurrent amplification may occur".into()));
        assert_eq!(check_looped_layer_preflight(&[], 0, 24, true)?, None);

        let glm = [LoopedSpan { start: 26, end_excl: 54, num_passes: 2 }];
        for layer in [26, 53] {
            assert!(matches!(check_looped_layer_preflight(&glm, layer, 78, false),
                Err(Error::InvalidArgument(msg)) if msg == format!(
                    "refusing --layer {layer} inside 2x-looped core L26..L53; target unlooped coda L54..L77 or pass --allow-looped-layer"
                )));
            assert_eq!(check_looped_layer_preflight(&glm, layer, 78, true)?,
                Some(format!("warning: wsp edit: --layer {layer} is inside 2x-looped core L26..L53; recurrent amplification may occur")));
        }
        for layer in [25, 54, 77] {
            assert_eq!(check_looped_layer_preflight(&glm, layer, 78, false)?, None);
        }
        Ok(())
    }

    #[test]
    fn budget_covers_protect_and_edit_records_after_overhead() -> Result<()> {
        let protect = [3, 4];
        let edit = [2, 1, 2];
        let thin = contrastive_coverage(14, 6, &protect, &edit);
        assert_eq!(thin, ProbeCoverage { protect: 1, edit: 3, total: 5, min_required: 18 });
        let msg = "wsp edit: --budget 14 covers 4/5 pairs (needs --budget >= 18 for full coverage)";
        for strict in [false, true] {
            let mut warnings = Vec::new();
            let result = check_probe_budget(14, &thin, strict, |w| warnings.push(w.to_owned()));
            assert_eq!(warnings, [format!("warning: {msg}")]);
            if strict {
                assert!(matches!(result, Err(Error::InvalidArgument(m)) if m == msg));
            } else {
                result?;
            }
        }
        for budget in [18, 19] {
            let full = contrastive_coverage(budget, 6, &protect, &edit);
            assert_eq!((full.protect, full.edit), (2, 3));
            check_probe_budget(budget, &full, true, |w| panic!("unexpected warning {w}"))?;
        }
        Ok(())
    }

    #[test]
    fn budget_preserves_primary_edit_and_handles_unfunded_overhead() {
        let protect = [4];
        let edit = [2, 2];
        let coverage = contrastive_coverage(11, 6, &protect, &edit);
        assert_eq!((coverage.protect, coverage.edit), (0, 2));
        let coverage = contrastive_coverage(5, 6, &protect, &edit);
        assert_eq!((coverage.protect, coverage.edit), (0, 0));
    }

    #[test]
    fn kv_budget_includes_deduplicated_guards_and_group_refresh() {
        use super::super::edit_nullspace::kv_probe_coverage;
        let axiom = |layer, token, computed| KvAxiomRecord {
            layer, expert: Some(0), key_pos: 0, target_pos: 0,
            prompt_tokens: vec![token, 0], target_prompt_tokens: vec![3, 0],
            v_delta_f64: if computed { None } else { Some(vec![0.0]) },
        };
        let axioms = [axiom(0, 1, false), axiom(0, 1, true), axiom(1, 2, false)];
        for (budget, kept) in [(21, 2), (22, 3)] {
            let cov = kv_probe_coverage(&axioms, budget, true, true, |layer| layer == 0);
            assert_eq!(cov, ProbeCoverage { protect: 0, edit: kept, total: 3, min_required: 22 });
        }
    }

}
