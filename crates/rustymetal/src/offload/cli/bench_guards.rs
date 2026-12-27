//! Shared synthetic-prompt generation, `--exact` long-prompt guard, and mode-label helpers
//! used by benchmark and long-context CLI commands.

use crate::kvcache::{KvCacheConfig, kv_quant_name};

/// Maximum prompt length allowed under `--exact` / `--t2` / `--cpu` without `--allow-slow-exact`.
pub const EXACT_LONG_PROMPT_LIMIT: usize = 4096;

/// Generate `len` deterministic vocab-safe synthetic token IDs, valid down to `vocab_size == 1`.
pub fn synthetic_prompt_tokens(len: usize, vocab_size: usize) -> Vec<u32> {
    let vocab_size = vocab_size.max(1);
    let lo = (vocab_size / 32).clamp(1, 1000).min(vocab_size.saturating_sub(1));
    let span = (vocab_size - lo).max(1);
    (0..len)
        .map(|i| (lo + (i.wrapping_mul(2_654_435_761) % span)) as u32)
        .collect()
}

/// Fail-fast guard against accidental long-context (`> 4096`) runs under Tier T2 (`--exact`/`--t2`/`--cpu`)
/// unless `--allow-slow-exact` is explicitly passed.
pub fn check_exact_prompt_len(
    command: &str,
    prompt_len: usize,
    exact_or_cpu: bool,
    allow_slow_exact: bool,
) -> core::result::Result<(), String> {
    if exact_or_cpu && !allow_slow_exact && prompt_len > EXACT_LONG_PROMPT_LIMIT {
        return Err(format!(
            "{command}: prompt length {prompt_len} exceeds {EXACT_LONG_PROMPT_LIMIT} under --exact/--t2/--cpu; \
             use <= {EXACT_LONG_PROMPT_LIMIT} for T2 parity, drop --exact for Tier T1 32K+ runs, \
             or pass --allow-slow-exact to override"
        ));
    }
    Ok(())
}

/// Canonical startup-banner label for a resolved [`KvCacheConfig`].
pub fn kv_mode_label(kv: &KvCacheConfig) -> String {
    let mut s = kv_quant_name(kv.quant);
    if let Some(sparse) = kv.dyadic_sparse {
        s.push_str(&format!("+sparse(k={})", sparse.top_k));
    }
    if let Some(dt) = kv.store_dtype {
        s.push_str(&format!("({})", dt.name()));
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn synthetic_prompt_tokens_valid_for_tiny_and_large_vocabs() {
        for vocab in [0usize, 1, 2, 3, 64, 1024, 32_000, 151_936] {
            let eff = vocab.max(1);
            let toks = synthetic_prompt_tokens(128, vocab);
            assert_eq!(toks.len(), 128);
            for &t in &toks {
                assert!((t as usize) < eff, "vocab={vocab}: token {t} out of range");
            }
            if vocab >= 64 {
                assert!(toks.iter().all(|&t| t >= 1), "vocab={vocab}: expected tokens >= 1");
            }
            if vocab == 32_000 {
                assert!(toks.iter().all(|&t| (1000..32_000).contains(&t)));
            }
        }
    }

    #[test]
    fn exact_prompt_guard_enforces_4096_boundary_and_override() {
        assert!(check_exact_prompt_len("bench-long", 4096, true, false).is_ok());
        assert!(check_exact_prompt_len("bench-long", 8192, false, false).is_ok());
        assert!(check_exact_prompt_len("bench-long", 8192, true, true).is_ok());
        let err = check_exact_prompt_len("bench-long", 4097, true, false).unwrap_err();
        assert!(err.contains("4097") && err.contains("4096") && err.contains("--allow-slow-exact"), "{err}");
    }
}
