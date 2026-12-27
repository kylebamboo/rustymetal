//! Fast GPU sealed blocks indexed by the paged allocator.

pub(crate) mod ops;
mod dyadic_state;
pub mod lru_dual;
pub(crate) mod seal_tx;
#[cfg(test)]
mod neon_route;
#[cfg(test)]
mod tests;

use reference::tq4::{SEAL_ROWS, SINK_ROWS};

pub(crate) const PAGE_TOKENS: usize = 64;
const _: () = assert!(PAGE_TOKENS == SEAL_ROWS);
pub(crate) const MAX_PAGES: usize = (1 << 16) - 1;
pub(crate) const ERR_MODE: &str = "paged sealed KV requires Fast GPU execution";
pub(crate) const ERR_REPLAY: &str = "paged sealed KV prefix ends inside a sealed page";

pub(crate) fn effective_sealed(quant: Option<crate::kvcache::KvQuant>, fast_gpu: bool) -> bool {
    use crate::kvcache::KvQuant;
    quant.is_some_and(KvQuant::is_sealed) || (fast_gpu && quant == Some(KvQuant::Tq4))
}

pub(crate) fn validate_mode(cfg: &crate::kvcache::KvCacheConfig, fast_gpu: bool) -> crate::Result<()> {
    use crate::{Error, kvcache::KvQuant};
    let sealed = cfg.quant.is_some_and(KvQuant::is_sealed);
    if cfg.dyadic_sparse.is_some() && !fast_gpu {
        return Err(Error::InvalidArgument("--paged-kv with --kv-sparse-top-k requires --fast on GPU".into()));
    }
    if sealed && !fast_gpu {
        return Err(Error::InvalidArgument("--paged-kv with sealed KV quantization requires --fast on GPU".into()));
    }
    if effective_sealed(cfg.quant, fast_gpu) && cfg.store_dtype == Some(crate::Dtype::F32) {
        return Err(Error::InvalidArgument("sealed KV requires --kv-dtype bf16, f16 or default".into()));
    }
    if cfg.dyadic_sparse.is_some_and(|s| s.top_k == 0) {
        return Err(Error::InvalidArgument("dyadic sparse top_k must be >= 1".into()));
    }
    if cfg.dyadic_sparse.is_some() && !effective_sealed(cfg.quant, fast_gpu) {
        return Err(Error::InvalidArgument("--paged-kv with --kv-sparse-top-k requires --kv-quant tq4, tq-k4v2, or tq-k3v2".into()));
    }
    if cfg.quant.is_some_and(|q| !q.is_sealed() && !matches!(q, KvQuant::Tq4 | KvQuant::TqK8V4)) {
        return Err(Error::InvalidArgument("--paged-kv supports only --kv-quant none, tq4, tq-k8v4, tq-k4v2, or tq-k3v2".into()));
    }
    Ok(())
}

pub(crate) fn pages(len: usize) -> usize {
    len.saturating_sub(SINK_ROWS).div_ceil(PAGE_TOKENS)
}

pub(crate) fn complete(len: usize) -> usize {
    len.saturating_sub(SINK_ROWS) / PAGE_TOKENS
}

pub(crate) fn boundary(page: usize) -> usize {
    SINK_ROWS + PAGE_TOKENS * page
}
